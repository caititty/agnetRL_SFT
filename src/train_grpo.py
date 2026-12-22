"""Day 03: Agent GRPO Reinforcement Learning on nvidia/When2Call (continuing from SFT LoRA)."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml
from datasets import Dataset, load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

from src.grpo_rewards import (
    CJK_RE,
    concise_think_reward_func,
    decision_and_tool_reward_func,
    format_reward_func,
    language_consistency_reward_func,
)
from src.train_sft import detect_hardware, find_latest_checkpoint

WHEN2CALL_SYSTEM_PROMPT = (
    "You are a careful tool-calling Agent. Before acting, think briefly inside <think>...</think> (under 80 words). "
    "Call a tool using <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> ONLY when an available tool "
    "matches the task AND all required parameters are provided. If required parameters are missing, ask a concise "
    "clarifying question instead of guessing. If no available tool can solve the request, politely state that you cannot perform it."
)

W2C_TOOLCALL_RE = re.compile(r"<TOOLCALL>\s*(\[.*?\])\s*</TOOLCALL>", re.DOTALL)


def parse_when2call_tools(raw_tools: Any) -> List[Dict[str, Any]]:
    """Parse nvidia/When2Call list of JSON-string tool specs into OpenAI/Qwen tool dicts."""
    if not raw_tools or not isinstance(raw_tools, list):
        return []
    parsed: List[Dict[str, Any]] = []
    for item in raw_tools:
        obj = json.loads(item) if isinstance(item, str) else item
        if not isinstance(obj, dict):
            continue
        if "function" in obj and isinstance(obj["function"], dict):
            parsed.append(obj)
        elif "name" in obj:
            params = obj.get("parameters", {"type": "object", "properties": {}})
            if isinstance(params, dict) and params.get("type") == "dict":
                params = {**params, "type": "object"}
            parsed.append(
                {
                    "type": "function",
                    "function": {
                        "name": obj["name"],
                        "description": obj.get("description", ""),
                        "parameters": params,
                    },
                }
            )
    return parsed


def classify_when2call_chosen(chosen_content: str) -> tuple[str, List[Dict[str, Any]]]:
    """Classify When2Call `chosen_response` into ('tool_call' | 'request_for_info' | 'cannot_answer', calls)."""
    m = W2C_TOOLCALL_RE.search(chosen_content or "")
    if m:
        try:
            calls = json.loads(m.group(1))
            if isinstance(calls, list) and calls and isinstance(calls[0], dict) and "name" in calls[0]:
                return "tool_call", calls
        except Exception:
            pass

    lower = (chosen_content or "").lower()
    if "?" in chosen_content or any(k in lower for k in ["could you", "please provide", "need to know", "specify", "which"]):
        return "request_for_info", []
    return "cannot_answer", []


def prepare_when2call_grpo_dataset(
    cfg: Dict[str, Any],
    tokenizer,
    drive_dir: str,
) -> Dataset:
    """Build a balanced GRPO prompt dataset from nvidia/When2Call (with Drive JSONL cache)."""
    dcfg = cfg["dataset"]
    seed = int(cfg["grpo"].get("seed", 42))
    max_samples = int(dcfg.get("max_samples", 400))
    tool_ratio = float(dcfg.get("balance_tool_ratio", 0.5))
    cache_rel = dcfg.get("cache_relpath")
    cache_path = (Path(drive_dir) / cache_rel) if cache_rel else None

    rows: List[Dict[str, Any]] = []
    if cache_path and cache_path.exists():
        print(f"[Cache] 检测到云盘已缓存的 When2Call GRPO 数据集：{cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    else:
        print(f"[Data] Loading {dcfg['name']} (config={dcfg.get('config')}, split={dcfg.get('split')})...")
        raw = load_dataset(dcfg["name"], dcfg.get("config", "train_pref"), split=dcfg.get("split", "train"))
        raw = raw.shuffle(seed=seed)

        target_tool = int(max_samples * tool_ratio)
        target_no_tool = max_samples - target_tool
        tool_rows: List[Dict[str, Any]] = []
        no_tool_rows: List[Dict[str, Any]] = []

        for item in raw:
            if len(tool_rows) >= target_tool and len(no_tool_rows) >= target_no_tool:
                break

            msgs = item.get("messages") or []
            chosen = (item.get("chosen_response") or {}).get("content", "")
            if not msgs or not chosen:
                continue

            tools = parse_when2call_tools(item.get("tools"))
            if not tools:
                continue

            mode, expected_calls = classify_when2call_chosen(chosen)
            user_text = " ".join(m.get("content", "") for m in msgs if m.get("role") == "user")
            lang = "zh" if CJK_RE.search(user_text) else "en"

            full_msgs = [{"role": "system", "content": WHEN2CALL_SYSTEM_PROMPT}] + msgs
            try:
                prompt_str = tokenizer.apply_chat_template(
                    full_msgs,
                    tools=tools,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                continue

            # Keep prompt length within budget
            if len(tokenizer.encode(prompt_str, add_special_tokens=False)) > int(cfg["grpo"].get("max_prompt_length", 1280)):
                continue

            rec = {
                "prompt": prompt_str,
                "expected_calls_json": json.dumps(expected_calls, ensure_ascii=False),
                "gt_mode": mode,
                "user_lang": lang,
            }
            if mode == "tool_call" and len(tool_rows) < target_tool:
                tool_rows.append(rec)
            elif mode != "tool_call" and len(no_tool_rows) < target_no_tool:
                no_tool_rows.append(rec)

        rows = tool_rows + no_tool_rows
        random.Random(seed).shuffle(rows)
        print(f"[Data] Prepared {len(rows)} GRPO prompts (tool_call={len(tool_rows)}, no_tool={len(no_tool_rows)})")

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[Cache] 已缓存到云盘：{cache_path}")

    return Dataset.from_list(rows)


def _dtype_kwarg(dtype: torch.dtype) -> Dict[str, Any]:
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    return {"dtype": dtype} if "dtype" in sig else {"torch_dtype": dtype}


def build_grpo_config(cfg: Dict[str, Any], hw: Dict[str, Any], checkpoint_dir: Path) -> GRPOConfig:
    gcfg = cfg["grpo"]
    sig_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())

    kwargs: Dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "num_train_epochs": gcfg.get("num_train_epochs", 1),
        "num_generations": int(gcfg.get("num_generations", 4)),
        "per_device_train_batch_size": int(gcfg.get("per_device_train_batch_size", 4)),
        "gradient_accumulation_steps": int(gcfg.get("gradient_accumulation_steps", 4)),
        "max_prompt_length": int(gcfg.get("max_prompt_length", 1280)),
        "max_completion_length": int(gcfg.get("max_completion_length", 384)),
        "learning_rate": float(gcfg.get("learning_rate", 1e-5)),
        "lr_scheduler_type": gcfg.get("lr_scheduler_type", "cosine"),
        "warmup_ratio": float(gcfg.get("warmup_ratio", 0.1)),
        "beta": float(gcfg.get("beta", 0.04)),
        "temperature": float(gcfg.get("temperature", 0.8)),
        "logging_steps": int(gcfg.get("logging_steps", 5)),
        "save_strategy": "steps",
        "save_steps": int(gcfg.get("save_steps", 25)),
        "save_total_limit": int(gcfg.get("save_total_limit", 2)),
        "bf16": hw["bf16"],
        "fp16": hw["fp16"],
        "tf32": bool(hw.get("tf32", False)),
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit" if hw["use_4bit"] else "adamw_torch",
        "report_to": "none",
        "seed": int(gcfg.get("seed", 42)),
    }
    if "gradient_checkpointing_kwargs" in sig_params:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    filtered = {k: v for k, v in kwargs.items() if k in sig_params}
    return GRPOConfig(**filtered)


def train_grpo(config_path: str, drive_dir: str, force: bool = False) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_name = cfg["run_name"]
    model_name = cfg["model_name"]
    base_out = Path(drive_dir)
    checkpoint_dir = base_out / "checkpoints" / run_name
    final_model_dir = base_out / "models" / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_model_dir.mkdir(parents=True, exist_ok=True)

    if (final_model_dir / "adapter_config.json").exists() and not force:
        print(f"[SKIP] 检测到已完成的 GRPO 权重：{final_model_dir}（如需重训请加 --force）")
        return final_model_dir

    sft_rel = cfg.get("sft_adapter_relpath")
    sft_adapter_dir = (base_out / sft_rel) if sft_rel else None
    has_sft_adapter = bool(sft_adapter_dir and (sft_adapter_dir / "adapter_config.json").exists())

    hw = detect_hardware(model_name, "auto")
    if hw.get("tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("=" * 68)
    print(f"GRPO Run   : {run_name}")
    print(f"Base Model : {model_name}")
    print(f"SFT Init   : {sft_adapter_dir if has_sft_adapter else 'None (starting from Base)'}")
    print(f"GPU        : {hw['gpu_name']} (CC {hw['compute_capability']}, {hw['vram_gb']} GB VRAM)")
    print(f"Precision  : {'bf16' if hw['bf16'] else 'fp16'} | 4-bit: {hw['use_4bit']}")
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"Final GRPO : {final_model_dir}")
    print("=" * 68)

    tokenizer = AutoTokenizer.from_pretrained(str(sft_adapter_dir) if has_sft_adapter else model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Crucial for batched rollout generation in GRPO!

    train_ds = prepare_when2call_grpo_dataset(cfg, tokenizer, drive_dir)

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
    peft_config: Optional[LoraConfig] = LoraConfig(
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

    if has_sft_adapter:
        if not hw["use_4bit"]:
            print(f"[Init] 将 Day 02 SFT LoRA 合并进基座作为 GRPO 初始策略与 KL 参考模型...")
            model = PeftModel.from_pretrained(model, str(sft_adapter_dir))
            model = model.merge_and_unload()
        else:
            print(f"[Init] 4-bit 模式下直接加载 Day 02 SFT LoRA 继续 GRPO 训练...")
            model = PeftModel.from_pretrained(model, str(sft_adapter_dir), is_trainable=True)
            peft_config = None

    grpo_config = build_grpo_config(cfg, hw, checkpoint_dir)

    reward_funcs = [
        format_reward_func,
        decision_and_tool_reward_func,
        concise_think_reward_func,
        language_consistency_reward_func,
    ]

    trainer_sig = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "reward_funcs": reward_funcs,
        "args": grpo_config,
        "train_dataset": train_ds,
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)

    latest_ckpt = find_latest_checkpoint(checkpoint_dir)
    if latest_ckpt and not force:
        print(f"[RESUME] 自动检测到 GRPO 断点，继续训练：{latest_ckpt}")
        train_result = trainer.train(resume_from_checkpoint=latest_ckpt)
    else:
        print("[GRPO] 开始 GRPO 强化学习训练...")
        train_result = trainer.train()

    trainer.model.save_pretrained(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    with open(final_model_dir / "grpo_config_snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    metrics = dict(train_result.metrics)
    metrics["gpu_name"] = hw["gpu_name"]
    metrics["sft_initialized"] = has_sft_adapter
    metrics["grpo_delta_on_merged_sft"] = bool(has_sft_adapter and not hw["use_4bit"])
    with open(final_model_dir / "grpo_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"[DONE] GRPO 强化学习权重已持久化保存到：{final_model_dir}")
    return final_model_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agent GRPO RL on nvidia/When2Call.")
    parser.add_argument("--config", type=str, default="configs/grpo_7b_when2call.yaml")
    parser.add_argument(
        "--drive-dir",
        type=str,
        default=os.environ.get("SFT_DRIVE_DIR", "outputs"),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    train_grpo(args.config, args.drive_dir, force=args.force)


if __name__ == "__main__":
    main()
