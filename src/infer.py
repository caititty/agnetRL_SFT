"""Inference & Base-vs-SFT comparison utility for LoRA fine-tuned models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_SYSTEM_PROMPT = (
    "你是一个严谨的 Agent 助手。调用工具前必须先在 <thought> 中分析需求，"
    "然后使用 <tool_call>{\"name\": \"工具名\", \"arguments\": {...}}</tool_call> 发出调用；"
    "如果无需工具则直接回答。可用工具：get_weather(city), calculator(expression), "
    "search_web(query), query_db(sql), create_calendar_event(title, time)。"
)

DEFAULT_TEST_PROMPTS = [
    "帮我查一下南京今天的天气。",
    "算一下 (256 * 18 + 512) / 4 等于多少？",
    "查一下 orders 表里最近 5 笔金额超过 500 的订单。",
    "帮我定个日程。",
]


def load_model_and_tokenizer(model_name: str, adapter_dir: Optional[str] = None):
    has_native_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir or model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_reply(
    model,
    tokenizer,
    user_prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def compare_base_and_sft(
    model_name: str,
    adapter_dir: str,
    prompts: Optional[List[str]] = None,
) -> None:
    """Compare outputs before (base) and after (LoRA SFT) without loading two copies."""
    prompts = prompts or DEFAULT_TEST_PROMPTS
    model, tokenizer = load_model_and_tokenizer(model_name, adapter_dir)

    for idx, prompt in enumerate(prompts, 1):
        print(f"\n{'=' * 70}\n[测试 {idx}] User: {prompt}\n{'-' * 70}")
        with model.disable_adapter():
            base_out = generate_reply(model, tokenizer, prompt)
        sft_out = generate_reply(model, tokenizer, prompt)
        print(f"[微调前 Base]\n{base_out}\n")
        print(f"[微调后 SFT ]\n{sft_out}")


def merge_lora_and_save(model_name: str, adapter_dir: str, merged_out_dir: str) -> Path:
    """Merge LoRA adapter into base weights (useful for vLLM or next-stage RL/GRPO)."""
    out = Path(merged_out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(model_name, adapter_dir)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(out), safe_serialization=True)
    tokenizer.save_pretrained(str(out))
    print(f"[MERGED] 合并后的完整模型已保存到：{out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference / Base-vs-SFT comparison / LoRA merge.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", type=str, default=None, help="Path to saved LoRA adapter in Drive")
    parser.add_argument("--compare", action="store_true", help="Compare Base vs SFT side-by-side")
    parser.add_argument("--prompt", type=str, default=None, help="Single user prompt to test")
    parser.add_argument("--merge-out", type=str, default=None, help="Merge LoRA and export to this dir")
    args = parser.parse_args()

    if args.merge_out:
        if not args.adapter:
            raise ValueError("--merge-out requires --adapter")
        merge_lora_and_save(args.model, args.adapter, args.merge_out)
        return

    if args.compare:
        if not args.adapter:
            raise ValueError("--compare requires --adapter")
        prompts = [args.prompt] if args.prompt else None
        compare_base_and_sft(args.model, args.adapter, prompts)
        return

    model, tokenizer = load_model_and_tokenizer(args.model, args.adapter)
    prompts = [args.prompt] if args.prompt else DEFAULT_TEST_PROMPTS
    for idx, prompt in enumerate(prompts, 1):
        print(f"\n{'=' * 60}\n[{idx}] User: {prompt}\n{'-' * 60}")
        print(generate_reply(model, tokenizer, prompt))


if __name__ == "__main__":
    main()
