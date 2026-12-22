"""Held-out evaluation on nvidia/When2Call (test/mcq) comparing SFT vs SFT+GRPO."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset
from peft import PeftModel

from src.grpo_rewards import THINK_BLOCK_RE, parse_qwen_tool_calls
from src.infer import load_model_and_tokenizer
from src.train_grpo import WHEN2CALL_SYSTEM_PROMPT, parse_when2call_tools


def sample_when2call_eval_cases(num_samples: int = 36, seed: int = 42) -> List[Dict[str, Any]]:
    """Sample balanced held-out test cases across tool_call, request_for_info, and cannot_answer."""
    ds = load_dataset("nvidia/When2Call", "test", split="mcq")
    buckets: Dict[str, List[Dict[str, Any]]] = {"tool_call": [], "request_for_info": [], "cannot_answer": []}

    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)
    per_bucket = max(1, num_samples // 3)

    for idx in indices:
        if all(len(v) >= per_bucket for v in buckets.values()):
            break
        row = ds[idx]
        label = row.get("correct_answer")
        if label not in buckets or len(buckets[label]) >= per_bucket:
            continue
        tools = parse_when2call_tools(row.get("tools"))
        if not tools or not row.get("question"):
            continue
        gt_tool_name = None
        if label == "tool_call":
            ans_tc = (row.get("answers") or {}).get("tool_call")
            try:
                tc_obj = json.loads(ans_tc) if isinstance(ans_tc, str) else ans_tc
                if isinstance(tc_obj, dict):
                    gt_tool_name = tc_obj.get("name")
            except Exception:
                pass
        buckets[label].append(
            {
                "question": row["question"],
                "tools": tools,
                "label": label,
                "gt_tool_name": gt_tool_name,
            }
        )

    cases = buckets["tool_call"] + buckets["request_for_info"] + buckets["cannot_answer"]
    return cases


@torch.inference_mode()
def evaluate_when2call(
    model,
    tokenizer,
    cases: List[Dict[str, Any]],
    label_name: str,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    decision_ok = 0
    tool_total = 0
    tool_name_ok = 0
    no_tool_total = 0
    anti_halluc_ok = 0
    think_lengths: List[int] = []

    for c in cases:
        messages = [
            {"role": "system", "content": WHEN2CALL_SYSTEM_PROMPT},
            {"role": "user", "content": c["question"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tools=c["tools"],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        out = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()

        m = THINK_BLOCK_RE.search(out)
        if m:
            think_lengths.append(len(m.group(1).strip()))
        visible = out.split("</think>", 1)[1].strip() if "</think>" in out else out
        calls, valid_json = parse_qwen_tool_calls(visible)

        if c["label"] == "tool_call":
            tool_total += 1
            if calls and valid_json:
                decision_ok += 1
                if not c["gt_tool_name"] or calls[0].get("name") == c["gt_tool_name"]:
                    tool_name_ok += 1
        else:
            no_tool_total += 1
            if not calls and "<tool_call>" not in visible:
                decision_ok += 1
                anti_halluc_ok += 1

    avg_think = int(sum(think_lengths) / len(think_lengths)) if think_lengths else 0
    return {
        "model": label_name,
        "decision_acc": f"{decision_ok}/{len(cases)} ({100 * decision_ok / max(1, len(cases)):.0f}%)",
        "tool_name_acc": f"{tool_name_ok}/{tool_total}",
        "anti_hallucination": f"{anti_halluc_ok}/{no_tool_total}",
        "avg_think_chars": f"{avg_think} chars",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SFT vs SFT+GRPO on held-out nvidia/When2Call test/mcq.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--sft-adapter", type=str, default=None, help="Day 02 SFT LoRA adapter path")
    parser.add_argument("--grpo-adapter", type=str, required=True, help="Day 03 GRPO LoRA adapter path")
    parser.add_argument("--num-samples", type=int, default=36)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    cases = sample_when2call_eval_cases(num_samples=args.num_samples)
    print(f"[Eval] Loaded {len(cases)} held-out nvidia/When2Call test/mcq cases")

    # Check metadata to know whether grpo_adapter is a delta on merged SFT (A100 bf16) or standalone LoRA (4-bit)
    metrics_path = Path(args.grpo_adapter) / "grpo_metrics.json"
    delta_on_merged_sft = True
    if metrics_path.exists():
        meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        delta_on_merged_sft = bool(meta.get("grpo_delta_on_merged_sft", True))

    if args.sft_adapter and delta_on_merged_sft:
        model, tokenizer = load_model_and_tokenizer(args.model, args.sft_adapter)
        if isinstance(model, PeftModel):
            model = model.merge_and_unload()
        model = PeftModel.from_pretrained(model, args.grpo_adapter)
        model.eval()
        before_label = "SFT-7B"
        results = []
        print(f"\n>>> 正在评测：{before_label}（GRPO 之前）...")
        with model.disable_adapter():
            results.append(evaluate_when2call(model, tokenizer, cases, before_label, args.max_new_tokens))
        print("\n>>> 正在评测：SFT+GRPO-7B（GRPO 之后）...")
        results.append(evaluate_when2call(model, tokenizer, cases, "SFT+GRPO", args.max_new_tokens))
    else:
        results = []
        if args.sft_adapter:
            model, tokenizer = load_model_and_tokenizer(args.model, args.sft_adapter)
            print("\n>>> 正在评测：SFT-7B（GRPO 之前）...")
            results.append(evaluate_when2call(model, tokenizer, cases, "SFT-7B", args.max_new_tokens))
            del model
            torch.cuda.empty_cache()
        model, tokenizer = load_model_and_tokenizer(args.model, args.grpo_adapter)
        print("\n>>> 正在评测：SFT+GRPO-7B（GRPO 之后）...")
        results.append(evaluate_when2call(model, tokenizer, cases, "SFT+GRPO", args.max_new_tokens))

    print("\n" + "=" * 82)
    print(f"{'模型':<12} | {'调用决策准确':<16} | {'工具名准确':<12} | {'防幻觉(不乱调)':<14} | {'平均思考长度'}")
    print("-" * 82)
    for r in results:
        print(
            f"{r['model']:<12} | {r['decision_acc']:<16} | {r['tool_name_acc']:<12} | "
            f"{r['anti_hallucination']:<14} | {r['avg_think_chars']}"
        )
    print("=" * 82)


if __name__ == "__main__":
    main()
