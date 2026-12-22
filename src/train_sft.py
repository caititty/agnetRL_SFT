"""SFT (LoRA / QLoRA) training entrypoint with Google Drive checkpointing, auto-resume & Assistant-Only Loss."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq
from trl import SFTConfig, SFTTrainer

from src.data_utils import load_sft_datasets_from_config


def detect_hardware(model_name: str, use_4bit_setting: Any) -> Dict[str, Any]:
    """Inspect GPU capabilities and resolve precision & quantization mode."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Please switch Colab runtime to GPU (L4 / A100).")

    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    major, minor = torch.cuda.get_device_capability(0)
    # PyTorch 2.5+ is_bf16_supported() returns True via emulation on T4 (CC 7.5),
    # but native bf16 GEMM (addmm) requires Compute Capability >= 8.0 (L4/A100/H100).
    bf16_supported = (major >= 8) and torch.cuda.is_bf16_supported()

    if isinstance(use_4bit_setting, str) and use_4bit_setting.lower() == "auto":
        is_large_model = any(tag in model_name.lower() for tag in ["7b", "8b", "14b", "32b"])
        use_4bit = (vram_gb < 20.0) or (is_large_model and vram_gb < 32.0)
    else:
        use_4bit = bool(use_4bit_setting)

    return {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "compute_capability": f"{major}.{minor}",
        "cc_major": major,
        "bf16": bf16_supported,
        "fp16": not bf16_supported,
        "tf32": major >= 8,
        "use_4bit": use_4bit,
        "torch_dtype": torch.bfloat16 if bf16_supported else torch.float16,
    }


def resolve_runtime_speed_settings(cfg: Dict[str, Any], hw: Dict[str, Any]) -> Dict[str, Any]:
    """Auto-accelerate training on A100/H100 while keeping L4/T4 OOM-safe and Effective BS invariant."""
    tcfg = cfg["training"]
    bs = int(tcfg.get("per_device_train_batch_size", 2))
    accum = int(tcfg.get("gradient_accumulation_steps", 4))
    gc_setting = tcfg.get("gradient_checkpointing", "auto")
    group_by_len = bool(tcfg.get("group_by_length", True))

    model_lower = cfg["model_name"].lower()
    is_7b_plus = any(tag in model_lower for tag in ["7b", "8b", "14b", "32b"])
    vram = hw["vram_gb"]

    # Resolve gradient_checkpointing and micro-batch size safely by VRAM tier
    if isinstance(gc_setting, str) and gc_setting.lower() == "auto":
        if vram >= 70.0:
            # A100 80GB / H100 80GB: disable grad checkpointing & double micro-batch while keeping effective BS fixed
            grad_ckpt = False
            if accum >= 2 and accum % 2 == 0:
                bs *= 2
                accum //= 2
        elif vram >= 38.0:
            # A100 40GB: safe to disable grad checkpointing for <=3B (with 2x micro-batch) or 7B (at bs<=2)
            if not is_7b_plus:
                grad_ckpt = False
                if accum >= 2 and accum % 2 == 0:
                    bs *= 2
                    accum //= 2
            else:
                grad_ckpt = bs > 2
        else:
            # L4 24GB / T4 15GB: keep grad checkpointing on to avoid OOM
            grad_ckpt = True
    else:
        grad_ckpt = bool(gc_setting)

    return {
        "per_device_train_batch_size": bs,
        "gradient_accumulation_steps": accum,
        "gradient_checkpointing": grad_ckpt,
        "tf32": bool(hw.get("tf32", False)),
        "group_by_length": group_by_len,
        "dataloader_num_workers": 2 if vram >= 20.0 else 0,
        "dataloader_pin_memory": True,
    }


def find_latest_checkpoint(checkpoint_dir: Path) -> str | None:
    """Return path to the highest-step checkpoint-* directory if present."""
    if not checkpoint_dir.exists():
        return None
    ckpts = []
    for p in checkpoint_dir.iterdir():
        if p.is_dir():
            m = re.match(r"^checkpoint-(\d+)$", p.name)
            if m:
                ckpts.append((int(m.group(1)), p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return str(ckpts[-1][1])


def build_sft_config(
    cfg: Dict[str, Any],
    hw: Dict[str, Any],
    speed: Dict[str, Any],
    checkpoint_dir: Path,
    has_eval: bool,
    pretokenized: bool,
) -> SFTConfig:
    """Build SFTConfig compatible across TRL 0.12+ versions."""
    tcfg = cfg["training"]
    sig_params = set(inspect.signature(SFTConfig.__init__).parameters.keys())

    kwargs: Dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "num_train_epochs": tcfg.get("num_train_epochs", 3),
        "per_device_train_batch_size": speed["per_device_train_batch_size"],
        "per_device_eval_batch_size": max(int(tcfg.get("per_device_eval_batch_size", 2)), speed["per_device_train_batch_size"]),
        "gradient_accumulation_steps": speed["gradient_accumulation_steps"],
        "learning_rate": float(tcfg.get("learning_rate", 2e-4)),
        "lr_scheduler_type": tcfg.get("lr_scheduler_type", "cosine"),
        "warmup_ratio": float(tcfg.get("warmup_ratio", 0.05)),
        "weight_decay": float(tcfg.get("weight_decay", 0.01)),
        "logging_steps": int(tcfg.get("logging_steps", 1)),
        "save_strategy": "steps",
        "save_steps": int(tcfg.get("save_steps", 10)),
        "save_total_limit": int(tcfg.get("save_total_limit", 2)),
        "bf16": hw["bf16"],
        "fp16": hw["fp16"],
        "tf32": speed["tf32"],
        "gradient_checkpointing": speed["gradient_checkpointing"],
        "group_by_length": speed["group_by_length"],
        "dataloader_num_workers": speed["dataloader_num_workers"],
        "dataloader_pin_memory": speed["dataloader_pin_memory"],
        "optim": "paged_adamw_8bit" if hw["use_4bit"] else "adamw_torch",
        "report_to": "none",
        "seed": int(tcfg.get("seed", 42)),
    }

    if kwargs["gradient_checkpointing"] and "gradient_checkpointing_kwargs" in sig_params:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    max_len = int(cfg.get("max_seq_length", 2048))
    if "max_length" in sig_params:
        kwargs["max_length"] = max_len
    elif "max_seq_length" in sig_params:
        kwargs["max_seq_length"] = max_len

    if pretokenized:
        if "dataset_kwargs" in sig_params:
            kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
        if "remove_unused_columns" in sig_params:
            kwargs["remove_unused_columns"] = False
    else:
        if "dataset_text_field" in sig_params:
            kwargs["dataset_text_field"] = "text"

    if has_eval:
        if "eval_strategy" in sig_params:
            kwargs["eval_strategy"] = "steps" if int(tcfg.get("save_steps", 10)) >= 50 else "epoch"
            if kwargs["eval_strategy"] == "steps" and "eval_steps" in sig_params:
                kwargs["eval_steps"] = int(tcfg.get("save_steps", 50))
        elif "evaluation_strategy" in sig_params:
            kwargs["evaluation_strategy"] = "epoch"

    filtered = {k: v for k, v in kwargs.items() if k in sig_params}
    return SFTConfig(**filtered)


def _dtype_kwarg(dtype: torch.dtype) -> Dict[str, Any]:
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    if "dtype" in sig:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def train(config_path: str, drive_dir: str, force: bool = False) -> Path:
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
        print(f"[SKIP] 检测到已完成训练的 LoRA 权重：{final_model_dir}")
        print("       如需重新训练，请加参数 --force 或修改 config 中的 run_name。")
        return final_model_dir

    hw = detect_hardware(model_name, cfg.get("use_4bit", "auto"))
    speed = resolve_runtime_speed_settings(cfg, hw)
    if speed["tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("=" * 64)
    print(f"Run Name   : {run_name}")
    print(f"Base Model : {model_name}")
    print(f"GPU        : {hw['gpu_name']} (CC {hw['compute_capability']}, {hw['vram_gb']} GB VRAM)")
    print(f"Precision  : {'bf16' if hw['bf16'] else 'fp16'} | 4-bit QLoRA: {hw['use_4bit']} | TF32: {speed['tf32']}")
    print(
        f"Auto-Speed : bs={speed['per_device_train_batch_size']} x accum={speed['gradient_accumulation_steps']} | "
        f"grad_ckpt={speed['gradient_checkpointing']} | group_by_length={speed['group_by_length']}"
    )
    print(f"Loss Mode  : {'Assistant-Only' if cfg.get('assistant_only_loss') else 'Full-Sequence'}")
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"Final LoRA : {final_model_dir}")
    print("=" * 64)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds, eval_ds = load_sft_datasets_from_config(cfg, tokenizer, drive_dir)
    pretokenized = "input_ids" in train_ds.column_names and "labels" in train_ds.column_names
    print(f"Loaded dataset -> train: {len(train_ds)}, eval: {len(eval_ds) if eval_ds else 0}, pretokenized={pretokenized}")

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

    sft_config = build_sft_config(
        cfg,
        hw,
        speed,
        checkpoint_dir,
        has_eval=eval_ds is not None,
        pretokenized=pretokenized,
    )

    trainer_sig = set(inspect.signature(SFTTrainer.__init__).parameters.keys())
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    if pretokenized:
        trainer_kwargs["data_collator"] = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            pad_to_multiple_of=8,
            label_pad_token_id=-100,
        )
    elif "dataset_text_field" in trainer_sig and not hasattr(sft_config, "dataset_text_field"):
        trainer_kwargs["dataset_text_field"] = "text"

    trainer = SFTTrainer(**trainer_kwargs)

    latest_ckpt = find_latest_checkpoint(checkpoint_dir)
    if latest_ckpt and not force:
        print(f"[RESUME] 自动检测到断点，继续训练：{latest_ckpt}")
        train_result = trainer.train(resume_from_checkpoint=latest_ckpt)
    else:
        print("[TRAIN] 开始新的 SFT 训练...")
        train_result = trainer.train()

    # Save LoRA adapter & tokenizer to Drive
    trainer.model.save_pretrained(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    with open(final_model_dir / "sft_config_snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    metrics = dict(train_result.metrics)
    metrics["gpu_name"] = hw["gpu_name"]
    metrics["use_4bit"] = hw["use_4bit"]
    metrics["assistant_only_loss"] = bool(cfg.get("assistant_only_loss", False))
    with open(final_model_dir / "train_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"[DONE] LoRA 权重已持久化保存到：{final_model_dir}")
    return final_model_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SFT LoRA fine-tuning with Drive persistence.")
    parser.add_argument("--config", type=str, default="configs/sft_lora.yaml")
    parser.add_argument(
        "--drive-dir",
        type=str,
        default=os.environ.get("SFT_DRIVE_DIR", "outputs"),
        help="Persistent root dir (e.g. /content/drive/MyDrive/agnetRL_SFT)",
    )
    parser.add_argument("--force", action="store_true", help="Force re-training even if LoRA exists")
    args = parser.parse_args()
    train(args.config, args.drive_dir, force=args.force)


if __name__ == "__main__":
    main()
