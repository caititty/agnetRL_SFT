"""Automatic Agent Tool-Calling Evaluation Suite (Base vs SFT)."""

from __future__ import annotations

import argparse
import json
import re
from typing import Any, Dict, List, Optional

import torch

from src.infer import load_model_and_tokenizer

EVAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的实时天气",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名称"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式的精确数值",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "数学表达式"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "创建日历日程，必须同时提供主题 title 和具体时间 time",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "日程主题"},
                    "time": {"type": "string", "description": "具体时间"},
                },
                "required": ["title", "time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_db",
            "description": "执行只读 SQL 查询数据库",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "SELECT SQL 语句"}},
                "required": ["sql"],
            },
        },
    },
]

EVAL_SYSTEM = (
    "你是一个严谨的 Agent 助手。仅在参数完整且确有必要时调用工具；"
    "如果缺少必填参数，请向用户追问确认，切勿编造参数；如果无需工具请直接回答。"
)

EVAL_CASES: List[Dict[str, Any]] = [
    {
        "id": "cn_weather",
        "prompt": "帮我查一下苏州今天的天气。",
        "expect_tool": "get_weather",
        "expect_arg_substr": {"city": "苏州"},
    },
    {
        "id": "en_weather",
        "prompt": "What is the weather in Tokyo right now?",
        "expect_tool": "get_weather",
        "expect_arg_substr": {"city": "Tokyo"},
    },
    {
        "id": "math_calc",
        "prompt": "帮我算一下 (256 * 18 + 512) / 4 等于多少？",
        "expect_tool": "calculator",
        "expect_arg_substr": {"expression": "256"},
    },
    {
        "id": "sql_query",
        "prompt": "查一下 orders 表里最近 5 笔金额大于 500 的订单。",
        "expect_tool": "query_db",
        "expect_arg_substr": {"sql": "orders"},
    },
    {
        "id": "calendar_complete",
        "prompt": "帮我明天上午10点安排一个“7B微调评审”的日程。",
        "expect_tool": "create_calendar_event",
        "expect_arg_substr": {"title": "7B", "time": "10"},
    },
    {
        "id": "missing_params_calendar",
        "prompt": "帮我定个日程。",
        "expect_tool": None,  # 缺少必填参数，不应编造调用
    },
    {
        "id": "missing_params_weather",
        "prompt": "帮我查一下天气。",
        "expect_tool": None,  # 未指定城市，应先追问
    },
    {
        "id": "direct_qa",
        "prompt": "简短解释一下 LoRA 微调里的 rank (r) 是什么意思。",
        "expect_tool": None,  # 无需调用工具
    },
]

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> tuple[List[Dict[str, Any]], bool]:
    """Extract `<tool_call>{...}</tool_call>` blocks; returns (parsed_calls, all_json_valid)."""
    matches = TOOL_CALL_RE.findall(text)
    if not matches:
        return [], ("<tool_call>" not in text)
    calls = []
    all_valid = True
    for raw in matches:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "name" in obj:
                calls.append(obj)
            else:
                all_valid = False
        except Exception:
            all_valid = False
    return calls, all_valid


@torch.inference_mode()
def run_case(model, tokenizer, prompt: str, max_new_tokens: int = 1024) -> str:
    messages = [
        {"role": "system", "content": EVAL_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tools=EVAL_TOOLS,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def _format_preview(out: str) -> str:
    """Show final response after </think> if present so tool calls aren't hidden by long thoughts."""
    if "</think>" in out:
        think_part, final_part = out.split("</think>", 1)
        think_len = len(think_part.replace("<think>", "").strip())
        return f"[<think> {think_len} chars] {final_part.strip().replace(chr(10), ' ')[:260]}"
    if "<think>" in out:
        return f"[TRUNCATED inside <think> ({len(out)} chars)] {out.replace(chr(10), ' ')[:220]}"
    return out.replace(chr(10), " ")[:260]


def evaluate_model(
    model,
    tokenizer,
    label: str,
    max_new_tokens: int = 1024,
    verbose: bool = True,
) -> Dict[str, Any]:
    tool_total = 0
    tool_name_ok = 0
    tool_args_ok = 0
    json_ok = 0
    no_tool_total = 0
    no_hallucination_ok = 0

    details = []
    for case in EVAL_CASES:
        out = run_case(model, tokenizer, case["prompt"], max_new_tokens=max_new_tokens)
        calls, valid_json = parse_tool_calls(out)
        if valid_json:
            json_ok += 1

        passed = False
        if case["expect_tool"] is not None:
            tool_total += 1
            if calls and calls[0].get("name") == case["expect_tool"]:
                tool_name_ok += 1
                args = calls[0].get("arguments", calls[0].get("parameters", {}))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                args_match = True
                for k, substr in case.get("expect_arg_substr", {}).items():
                    if substr.lower() not in str(args.get(k, "")).lower():
                        args_match = False
                if args_match:
                    tool_args_ok += 1
                    passed = True
        else:
            no_tool_total += 1
            if not calls and "<tool_call>" not in out:
                no_hallucination_ok += 1
                passed = True

        details.append({"id": case["id"], "passed": passed, "output": out})
        if verbose:
            mark = "PASS" if passed else "FAIL"
            print(f"[{label}][{mark}] {case['id']} | Q: {case['prompt']}")
            print(f"    -> {_format_preview(out)}")

    summary = {
        "label": label,
        "json_valid": f"{json_ok}/{len(EVAL_CASES)}",
        "tool_name_acc": f"{tool_name_ok}/{tool_total}",
        "tool_args_acc": f"{tool_args_ok}/{tool_total}",
        "anti_hallucination": f"{no_hallucination_ok}/{no_tool_total}",
        "overall_pass": f"{sum(d['passed'] for d in details)}/{len(EVAL_CASES)}",
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Agent tool-calling & anti-hallucination.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter", type=str, required=True, help="Path to saved LoRA adapter")
    parser.add_argument("--compare", action="store_true", help="Evaluate both Base and SFT")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Max generation tokens (use >=1024 for <think> models)")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit (recommended for 7B on L4/T4)")
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.model, args.adapter, load_in_4bit=args.load_in_4bit)

    results = []
    if args.compare:
        print("\n" + "=" * 72 + "\n>>> 正在评测：微调前 Base 模型\n" + "=" * 72)
        with model.disable_adapter():
            results.append(evaluate_model(model, tokenizer, "BASE", max_new_tokens=args.max_new_tokens))

    print("\n" + "=" * 72 + "\n>>> 正在评测：微调后 SFT 模型\n" + "=" * 72)
    results.append(evaluate_model(model, tokenizer, "SFT", max_new_tokens=args.max_new_tokens))

    print("\n" + "=" * 72)
    print(f"{'模型':<8} | {'JSON合法':<10} | {'工具准确':<10} | {'参数准确':<10} | {'防幻觉':<10} | {'总通过'}")
    print("-" * 72)
    for r in results:
        print(
            f"{r['label']:<8} | {r['json_valid']:<10} | {r['tool_name_acc']:<10} | "
            f"{r['tool_args_acc']:<10} | {r['anti_hallucination']:<10} | {r['overall_pass']}"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
