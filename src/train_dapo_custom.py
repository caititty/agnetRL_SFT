"""Custom Pure-PyTorch DAPO / Dr.GRPO Trainer for Tool-Calling Agents (No TRL Black-Box).

Implements 4 modern post-training improvements over vanilla GRPO:
1. Clip-Higher (asymmetric PPO clipping: [1 - eps_low, 1 + eps_high]) to prevent entropy collapse.
2. Dynamic Sampling: skips zero-variance / zero-advantage rollout groups to save compute.
3. Dr.GRPO unbiased advantage estimation (removes std division difficulty bias; switchable to 'grpo' for ablations).
4. Token-Level global policy loss normalization (eliminates sequence-length bias / Overthinking).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from src.grpo_rewards import (
    concise_think_reward_func,
    decision_and_tool_reward_func,
    format_reward_func,
    language_consistency_reward_func,
)
from src.train_grpo import prepare_when2call_grpo_dataset
from src.train_sft import detect_hardware, find_latest_checkpoint


def compute_advantages(rewards: torch.Tensor, mode: str = "dr_grpo") -> torch.Tensor:
    """Compute group-relative advantages: Dr.GRPO (unbiased) or standard GRPO."""
    mean = rewards.mean()
    if mode == "dr_grpo":
        return torch.clamp(rewards - mean, -4.0, 4.0)
    std = rewards.std(unbiased=False)
    return torch.clamp((rewards - mean) / (std + 1e-4), -4.0, 4.0)


def compute_dapo_token_loss(
    cur_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    comp_mask: torch.Tensor,
    total_group_tokens: torch.Tensor,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    beta: float = 0.04,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DAPO / Dr.GRPO token-level objective with Clip-Higher and Schulman k3 KL penalty.

    Shapes:
      cur_logps, old_logps, ref_logps, comp_mask: [B, T]
      advantages: [B]
    Returns:
      (loss, mean_kl, clip_fraction)
    """
    log_ratio = torch.clamp(cur_logps - old_logps, -10.0, 10.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)

    adv = advantages.unsqueeze(1)  # [B, 1]
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss_tok = -torch.min(surr1, surr2)

    # Unbiased Schulman k3 KL estimator: exp(ref - cur) - (ref - cur) - 1 >= 0
    ref_diff = torch.clamp(ref_logps - cur_logps, -10.0, 10.0)
    kl_tok = torch.exp(ref_diff) - ref_diff - 1.0

    denom = total_group_tokens.clamp(min=1.0)
    loss = ((pg_loss_tok + beta * kl_tok) * comp_mask).sum() / denom

    with torch.no_grad():
        chunk_tokens = comp_mask.sum().clamp(min=1.0)
        mean_kl = (kl_tok * comp_mask).sum() / chunk_tokens
        is_clipped = ((ratio < (1.0 - clip_low)) | (ratio > (1.0 + clip_high))).float()
        clip_frac = (is_clipped * comp_mask).sum() / chunk_tokens

    return loss, mean_kl, clip_frac


def build_completion_mask(comp_ids: torch.Tensor, stop_token_ids: List[int]) -> torch.Tensor:
    """Create binary mask [G, T]: 1 up to and including the first stop token, 0 thereafter."""
    bsz, seq_len = comp_ids.shape
    mask = torch.zeros((bsz, seq_len), dtype=torch.float32, device=comp_ids.device)
    stop_set = set(stop_token_ids)
    for i in range(bsz):
        row = comp_ids[i].tolist()
        end = seq_len
        for j, tok in enumerate(row):
            if tok in stop_set:
                end = j + 1  # include stop token so policy learns when to terminate
                break
        mask[i, :end] = 1.0
    return mask


def compute_per_token_logps_and_entropy(
    model,
    full_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    need_entropy: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute per-token log-probabilities over the completion span only (saves VRAM)."""
    outputs = model(input_ids=full_ids, attention_mask=attention_mask, use_cache=False)
    # Slice completion logits BEFORE casting to fp32 to avoid huge prompt-vocab fp32 tensor
    comp_logits = outputs.logits[:, prompt_len - 1 : -1, :].float()
    target_ids = full_ids[:, prompt_len:]

    log_probs = F.log_softmax(comp_logits, dim=-1)
    token_logps = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

    entropy = None
    if need_entropy:
        with torch.no_grad():
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=-1)
    return token_logps, entropy


def _dtype_kwarg(dtype: torch.dtype) -> Dict[str, Any]:
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    return {"dtype": dtype} if "dtype" in sig else {"torch_dtype": dtype}


def _score_group(completions: List[str], sample: Dict[str, Any]) -> Dict[str, List[float]]:
    n = len(completions)
    exp_list = [sample["expected_calls_json"]] * n
    mode_list = [sample["gt_mode"]] * n
    lang_list = [sample["user_lang"]] * n

    r_fmt = format_reward_func(completions)
    r_dec = decision_and_tool_reward_func(completions, exp_list, mode_list)
    r_len = concise_think_reward_func(completions)
    r_lng = language_consistency_reward_func(completions, lang_list)
    total = [a + b + c + d for a, b, c, d in zip(r_fmt, r_dec, r_len, r_lng)]
    return {
        "total": total,
        "format": r_fmt,
        "decision": r_dec,
        "concise": r_len,
        "lang": r_lng,
    }


def train_dapo(config_path: str, drive_dir: str, force: bool = False) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_name = cfg["run_name"]
    model_name = cfg["model_name"]
    gcfg = cfg["grpo"]

    base_out = Path(drive_dir)
    checkpoint_dir = base_out / "checkpoints" / run_name
    final_model_dir = base_out / "models" / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_model_dir.mkdir(parents=True, exist_ok=True)

    if (final_model_dir / "adapter_config.json").exists() and not force:
        print(f"[SKIP] 检测到已完成的 DAPO/Dr.GRPO 权重：{final_model_dir}（如需重训请加 --force）")
        return final_model_dir

    seed = int(gcfg.get("seed", 42))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    sft_rel = cfg.get("sft_adapter_relpath")
    sft_adapter_dir = (base_out / sft_rel) if sft_rel else None
    has_sft_adapter = bool(sft_adapter_dir and (sft_adapter_dir / "adapter_config.json").exists())

    hw = detect_hardware(model_name, "auto")
    if hw.get("tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("=" * 72)
    print(f"Custom Engine : Pure-PyTorch DAPO / Dr.GRPO (No TRL Black-Box)")
    print(f"Run Name      : {run_name}")
    print(f"Base Model    : {model_name}")
    print(f"SFT Init      : {sft_adapter_dir if has_sft_adapter else 'None (Base)'}")
    print(f"GPU           : {hw['gpu_name']} (CC {hw['compute_capability']}, {hw['vram_gb']} GB VRAM)")
    print(
        f"Algorithm     : adv={gcfg.get('advantage_mode', 'dr_grpo')} | "
        f"clip=[-{gcfg.get('clip_low', 0.2)}, +{gcfg.get('clip_high', 0.28)}] | "
        f"beta={gcfg.get('beta', 0.04)} | dynamic_sampling={gcfg.get('dynamic_sampling', True)}"
    )
    print(f"Final Model   : {final_model_dir}")
    print("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(str(sft_adapter_dir) if has_sft_adapter else model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    stop_token_ids = [tokenizer.eos_token_id]
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_token_ids:
        stop_token_ids.append(im_end_id)

    train_ds = prepare_when2call_grpo_dataset(cfg, tokenizer, drive_dir)
    samples = list(train_ds)

    model_kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
        "attn_implementation": "sdpa",
    }
    if hw["use_4bit"]:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=hw["torch_dtype"],
            bnb_4bit_use_double_quant=True,
        )
    else:
        model_kwargs.update(_dtype_kwarg(hw["torch_dtype"]))

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.config.use_cache = False

    lcfg = cfg["lora"]
    peft_config = LoraConfig(
        r=int(lcfg.get("r", 16)),
        lora_alpha=int(lcfg.get("lora_alpha", 32)),
        lora_dropout=float(lcfg.get("lora_dropout", 0.05)),
        target_modules=lcfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Resume support
    latest_ckpt = None if force else find_latest_checkpoint(checkpoint_dir)
    start_sample_idx = 0
    global_step = 0
    history: List[Dict[str, Any]] = []

    if has_sft_adapter and not hw["use_4bit"]:
        print("[Init] 合并 Day 02 SFT LoRA 到基座作为初始策略与 KL 参考模型...")
        model = PeftModel.from_pretrained(model, str(sft_adapter_dir))
        model = model.merge_and_unload()

    if latest_ckpt:
        print(f"[RESUME] 自动从断点恢复：{latest_ckpt}")
        model = PeftModel.from_pretrained(model, latest_ckpt, is_trainable=True)
        state_file = Path(latest_ckpt) / "dapo_state.json"
        if state_file.exists():
            st = json.loads(state_file.read_text(encoding="utf-8"))
            start_sample_idx = int(st.get("next_sample_idx", 0))
            global_step = int(st.get("global_step", 0))
            history = list(st.get("history", []))
    elif has_sft_adapter and hw["use_4bit"]:
        print("[Init] 4-bit 模式加载 Day 02 SFT LoRA 继续强化学习...")
        model = PeftModel.from_pretrained(model, str(sft_adapter_dir), is_trainable=True)
    else:
        model = get_peft_model(model, peft_config)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    num_epochs = int(gcfg.get("num_train_epochs", 1))
    num_generations = int(gcfg.get("num_generations", 4))
    micro_bs = int(gcfg.get("micro_batch_size", 2))
    grad_accum_groups = int(gcfg.get("grad_accum_groups", 4))
    inner_epochs = int(gcfg.get("inner_epochs", 1))
    max_comp_len = int(gcfg.get("max_completion_length", 384))
    adv_mode = str(gcfg.get("advantage_mode", "dr_grpo"))
    clip_low = float(gcfg.get("clip_low", 0.20))
    clip_high = float(gcfg.get("clip_high", 0.28))
    beta = float(gcfg.get("beta", 0.04))
    dynamic_sampling = bool(gcfg.get("dynamic_sampling", True))
    temperature = float(gcfg.get("temperature", 0.8))
    top_p = float(gcfg.get("top_p", 0.95))
    logging_steps = int(gcfg.get("logging_steps", 2))
    save_steps = int(gcfg.get("save_steps", 20))
    max_grad_norm = float(gcfg.get("max_grad_norm", 1.0))

    total_samples = len(samples) * num_epochs
    est_total_steps = max(1, math.ceil(total_samples / grad_accum_groups))
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(gcfg.get("learning_rate", 1e-5)),
        weight_decay=float(gcfg.get("weight_decay", 0.01)),
    )
    warmup_steps = int(est_total_steps * float(gcfg.get("warmup_ratio", 0.1)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, est_total_steps)
    # Fast-forward scheduler if resuming
    for _ in range(global_step):
        scheduler.step()

    device = next(model.parameters()).device
    valid_groups_in_accum = 0
    skipped_zero_adv = 0
    window_metrics: List[Dict[str, float]] = []
    t_start = time.time()

    optimizer.zero_grad()
    print(f"[DAPO] 开始训练：总样本 {total_samples}，预计约 {est_total_steps} 步（每题 G={num_generations} 条轨迹）")

    for flat_idx in range(start_sample_idx, total_samples):
        sample = samples[flat_idx % len(samples)]

        # 1) Batched Group Rollout (G completions for 1 prompt)
        enc = tokenizer(sample["prompt"], return_tensors="pt", add_special_tokens=False).to(device)
        prompt_ids = enc["input_ids"].repeat(num_generations, 1)
        prompt_mask = enc["attention_mask"].repeat(num_generations, 1)
        prompt_len = prompt_ids.shape[1]

        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            full_ids = model.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                max_new_tokens=max_comp_len,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=stop_token_ids,
            )
        model.config.use_cache = False
        model.train()

        comp_ids = full_ids[:, prompt_len:]
        if comp_ids.shape[1] == 0:
            continue

        comp_mask = build_completion_mask(comp_ids, stop_token_ids)
        full_attn_mask = torch.cat([prompt_mask, comp_mask.long()], dim=1)
        completions_text = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)

        # 2) Verifiable Rule-Based Rewards
        scores = _score_group(completions_text, sample)
        rewards = torch.tensor(scores["total"], dtype=torch.float32, device=device)

        # 3) Dynamic Sampling: skip zero-variance groups (all identical rewards -> zero gradient)
        if dynamic_sampling and float(rewards.std(unbiased=False).item()) < 1e-6:
            skipped_zero_adv += 1
            continue

        advantages = compute_advantages(rewards, mode=adv_mode)
        total_group_tokens = comp_mask.sum().clamp(min=1.0)

        # 4) Cache old_logps (current policy) & ref_logps (frozen SFT policy via disable_adapter)
        old_logps_chunks: List[torch.Tensor] = []
        ref_logps_chunks: List[torch.Tensor] = []
        ent_vals: List[float] = []

        with torch.no_grad():
            for s in range(0, num_generations, micro_bs):
                e = min(s + micro_bs, num_generations)
                olp, ent = compute_per_token_logps_and_entropy(
                    model, full_ids[s:e], full_attn_mask[s:e], prompt_len, need_entropy=True
                )
                old_logps_chunks.append(olp.detach())
                if ent is not None:
                    ent_vals.append(float(((ent * comp_mask[s:e]).sum() / comp_mask[s:e].sum().clamp(min=1.0)).item()))

                if beta > 0.0:
                    with model.disable_adapter():
                        rlp, _ = compute_per_token_logps_and_entropy(
                            model, full_ids[s:e], full_attn_mask[s:e], prompt_len, need_entropy=False
                        )
                    ref_logps_chunks.append(rlp.detach())
                else:
                    ref_logps_chunks.append(olp.detach())

        # 5) DAPO / Dr.GRPO Policy Update (micro-batched over the G trajectories)
        group_loss_val = 0.0
        kl_vals: List[float] = []
        clip_vals: List[float] = []

        for _ in range(inner_epochs):
            for chunk_idx, s in enumerate(range(0, num_generations, micro_bs)):
                e = min(s + micro_bs, num_generations)
                cur_logps, _ = compute_per_token_logps_and_entropy(
                    model, full_ids[s:e], full_attn_mask[s:e], prompt_len, need_entropy=False
                )
                loss, mean_kl, clip_frac = compute_dapo_token_loss(
                    cur_logps=cur_logps,
                    old_logps=old_logps_chunks[chunk_idx],
                    ref_logps=ref_logps_chunks[chunk_idx],
                    advantages=advantages[s:e],
                    comp_mask=comp_mask[s:e],
                    total_group_tokens=total_group_tokens,
                    clip_low=clip_low,
                    clip_high=clip_high,
                    beta=beta,
                )
                scaled_loss = loss / (grad_accum_groups * inner_epochs)
                scaled_loss.backward()

                group_loss_val += float(loss.item())
                kl_vals.append(float(mean_kl.item()))
                clip_vals.append(float(clip_frac.item()))

        avg_comp_len = float(comp_mask.sum(dim=1).mean().item())
        window_metrics.append(
            {
                "loss": group_loss_val / inner_epochs,
                "reward": float(rewards.mean().item()),
                "r_decision": sum(scores["decision"]) / num_generations,
                "r_concise": sum(scores["concise"]) / num_generations,
                "r_format": sum(scores["format"]) / num_generations,
                "kl": sum(kl_vals) / max(1, len(kl_vals)),
                "entropy": sum(ent_vals) / max(1, len(ent_vals)),
                "clip_frac": sum(clip_vals) / max(1, len(clip_vals)),
                "comp_len": avg_comp_len,
            }
        )
        valid_groups_in_accum += 1

        # Optimizer step when grad_accum_groups valid groups have accumulated
        if valid_groups_in_accum >= grad_accum_groups:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1
            valid_groups_in_accum = 0

            avg_m = {k: sum(m[k] for m in window_metrics) / len(window_metrics) for k in window_metrics[0]}
            avg_m["step"] = global_step
            avg_m["sample_idx"] = flat_idx + 1
            avg_m["lr"] = float(scheduler.get_last_lr()[0])
            avg_m["grad_norm"] = grad_norm
            avg_m["skipped_zero_adv"] = skipped_zero_adv
            history.append(avg_m)
            window_metrics.clear()

            if global_step % logging_steps == 0 or global_step == 1:
                elapsed = (time.time() - t_start) / 60.0
                print(
                    f"[Step {global_step:3d} | {flat_idx+1:3d}/{total_samples} | {elapsed:4.1f}m] "
                    f"reward={avg_m['reward']:+.3f} (dec={avg_m['r_decision']:+.2f}, len_r={avg_m['r_concise']:+.2f}) | "
                    f"comp_len={avg_m['comp_len']:5.1f} | kl={avg_m['kl']:.4f} | "
                    f"ent={avg_m['entropy']:.3f} | clip={avg_m['clip_frac']:.3f} | skip0={skipped_zero_adv}"
                )

            if global_step % save_steps == 0:
                ckpt_path = checkpoint_dir / f"checkpoint-{global_step}"
                ckpt_path.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_path))
                (ckpt_path / "dapo_state.json").write_text(
                    json.dumps(
                        {"global_step": global_step, "next_sample_idx": flat_idx + 1, "history": history},
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                print(f"[CKPT] 已保存断点到云盘：{ckpt_path}")

            if global_step % 5 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Flush any remaining accumulated gradients cleanly
    if valid_groups_in_accum > 0 and window_metrics:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        global_step += 1
        avg_m = {k: sum(m[k] for m in window_metrics) / len(window_metrics) for k in window_metrics[0]}
        avg_m["step"] = global_step
        avg_m["sample_idx"] = total_samples
        avg_m["lr"] = float(scheduler.get_last_lr()[0])
        avg_m["grad_norm"] = grad_norm
        avg_m["skipped_zero_adv"] = skipped_zero_adv
        history.append(avg_m)
        window_metrics.clear()

    # Save final DAPO LoRA adapter, history, and metadata
    model.save_pretrained(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))
    with open(final_model_dir / "dapo_config_snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    (final_model_dir / "dapo_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "engine": "custom_pure_pytorch_dapo",
        "advantage_mode": adv_mode,
        "clip_low": clip_low,
        "clip_high": clip_high,
        "beta": beta,
        "dynamic_sampling": dynamic_sampling,
        "total_steps": global_step,
        "skipped_zero_adv_groups": skipped_zero_adv,
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "gpu_name": hw["gpu_name"],
        "sft_initialized": has_sft_adapter,
        "grpo_delta_on_merged_sft": bool(has_sft_adapter and not hw["use_4bit"]),
    }
    (final_model_dir / "grpo_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[DONE] 纯 PyTorch DAPO/Dr.GRPO 权重与训练曲线日志已保存到：{final_model_dir}")
    return final_model_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run custom Pure-PyTorch DAPO/Dr.GRPO on nvidia/When2Call.")
    parser.add_argument("--config", type=str, default="configs/dapo_7b_when2call.yaml")
    parser.add_argument("--drive-dir", type=str, default=os.environ.get("SFT_DRIVE_DIR", "outputs"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    train_dapo(args.config, args.drive_dir, force=args.force)


if __name__ == "__main__":
    main()
