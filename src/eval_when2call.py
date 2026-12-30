"""Held-out evaluation on nvidia/When2Call (test/mcq) supporting full 4-way ablation & JSON export."""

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


def sample_when2call_eval_cases(num_samples: int = 48, seed: int = 42) -> List[Dict[str, Any]]:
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

    return buckets["tool_call"] + buckets["request_for_info"] + buckets["cannot_answer"]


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
    comp_char_lengths: List[int] = []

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
        comp_char_lengths.append(len(out))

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
    avg_total_chars = int(sum(comp_char_lengths) / len(comp_char_lengths)) if comp_char_lengths else 0
    return {
        "model": label_name,
        "decision_ok": decision_ok,
        "total": len(cases),
        "decision_acc_pct": round(100.0 * decision_ok / max(1, len(cases)), 1),
        "decision_acc": f"{decision_ok}/{len(cases)} ({100 * decision_ok / max(1, len(cases)):.1f}%)",
        "tool_name_acc": f"{tool_name_ok}/{tool_total} ({100 * tool_name_ok / max(1, tool_total):.1f}%)",
        "anti_hallucination": f"{anti_halluc_ok}/{no_tool_total} ({100 * anti_halluc_ok / max(1, no_tool_total):.1f}%)",
        "avg_think_chars": f"{avg_think} chars",
        "avg_output_chars": f"{avg_total_chars} chars",
    }


def _eval_one_adapter(
    base_model_name: str,
    adapter_path: Optional[str],
    sft_adapter_path: Optional[str],
    cases: List[Dict[str, Any]],
    label: str,
    max_new_tokens: int,
) -> Dict[str, Any]:
    """Load and evaluate one candidate cleanly, handling merged-SFT delta vs standalone LoRA."""
    delta_on_merged_sft = False
    if adapter_path:
        metrics_path = Path(adapter_path) / "grpo_metrics.json"
        if metrics_path.exists():
            meta = json.loads(metrics_path.read_text(encoding="utf-8"))
            delta_on_merged_sft = bool(meta.get("grpo_delta_on_merged_sft", False))

    if adapter_path and sft_adapter_path and delta_on_merged_sft:
        model, tokenizer = load_model_and_tokenizer(base_model_name, sft_adapter_path)
        if isinstance(model, PeftModel):
            model = model.merge_and_unload()
        model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
    else:
        model, tokenizer = load_model_and_tokenizer(base_model_name, adapter_path)

    print(f"\n>>> 正在评测：{label} ({adapter_path or 'Base'}) ...")
    res = evaluate_when2call(model, tokenizer, cases, label, max_new_tokens=max_new_tokens)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base / SFT / TRL-GRPO / Custom-DAPO on nvidia/When2Call.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--include-base", action="store_true", help="Also evaluate raw Base model")
    parser.add_argument("--sft-adapter", type=str, default=None, help="Day 02 SFT LoRA adapter path")
    parser.add_argument("--grpo-adapter", type=str, default=None, help="Standard TRL GRPO adapter path")
    parser.add_argument("--dapo-adapter", type=str, default=None, help="Custom DAPO/Dr.GRPO adapter path")
    parser.add_argument("--num-samples", type=int, default=48)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--save-json", type=str, default=None, help="Optional JSON path to save scoreboard to Drive")
    args = parser.parse_args()

    cases = sample_when2call_eval_cases(num_samples=args.num_samples)
    print(f"[Eval] Loaded {len(cases)} held-out nvidia/When2Call test/mcq cases (balanced 3-way)")

    results: List[Dict[str, Any]] = []
    if args.include_base:
        results.append(_eval_one_adapter(args.model, None, None, cases, "BASE-7B", args.max_new_tokens))
    if args.sft_adapter and Path(args.sft_adapter).exists():
        results.append(_eval_one_adapter(args.model, args.sft_adapter, None, cases, "SFT-7B", args.max_new_tokens))
    if args.grpo_adapter and Path(args.grpo_adapter).exists():
        results.append(_eval_one_adapter(args.model, args.grpo_adapter, args.sft_adapter, cases, "TRL-GRPO", args.max_new_tokens))
    if args.dapo_adapter and Path(args.dapo_adapter).exists():
        results.append(_eval_one_adapter(args.model, args.dapo_adapter, args.sft_adapter, cases, "DAPO-DrGRPO", args.max_new_tokens))

    print("\n" + "=" * 96)
    print(f"{'模型':<12} | {'调用决策准确':<18} | {'工具名准确':<16} | {'防幻觉(不乱调)':<18} | {'平均思考/总长'}")
    print("-" * 96)
    for r in results:
        print(
            f"{r['model']:<12} | {r['decision_acc']:<18} | {r['tool_name_acc']:<16} | "
            f"{r['anti_hallucination']:<18} | {r['avg_think_chars']} / {r['avg_output_chars']}"
        )
    print("=" * 96)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Saved] 消融评测结果已持久化保存到：{out_path}")


if __name__ == "__main__":
    main()
