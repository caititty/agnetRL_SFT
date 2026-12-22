"""Verifiable Rule-Based Reward Functions (RLVR) for nvidia/When2Call Agent GRPO."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def extract_completion_text(completion: Any) -> str:
    """Handle both plain string completions and conversational list[dict] completions."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))
        return str(first)
    return str(completion or "")


def parse_qwen_tool_calls(text: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Parse `<tool_call>{...}</tool_call>` blocks. Returns (calls, json_all_valid)."""
    matches = TOOL_CALL_TAG_RE.findall(text)
    if not matches:
        # Invalid if model opened a broken <tool_call> tag without valid JSON
        return [], ("<tool_call>" not in text)
    calls: List[Dict[str, Any]] = []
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


def _norm_val(v: Any) -> str:
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True, ensure_ascii=False).strip().lower()
    return str(v).strip().lower()


def _args_f1(pred_args: Any, gt_args: Any) -> float:
    """Compute key-value F1 similarity between predicted and ground-truth tool arguments."""
    if isinstance(pred_args, str):
        try:
            pred_args = json.loads(pred_args)
        except Exception:
            pred_args = {}
    if not isinstance(pred_args, dict):
        pred_args = {}
    if not isinstance(gt_args, dict):
        gt_args = {}

    if not gt_args and not pred_args:
        return 1.0
    if not gt_args or not pred_args:
        return 0.0

    gt_items = {(str(k).lower(), _norm_val(v)) for k, v in gt_args.items()}
    pred_items = {(str(k).lower(), _norm_val(v)) for k, v in pred_args.items()}

    # Full exact match on key+value, plus partial credit for matching key names
    exact_hits = len(gt_items & pred_items)
    key_hits = len({k for k, _ in gt_items} & {k for k, _ in pred_items})

    exact_f1 = (2.0 * exact_hits) / (len(gt_items) + len(pred_items))
    key_f1 = (2.0 * key_hits) / (len(gt_items) + len(pred_items))
    return 0.75 * exact_f1 + 0.25 * key_f1


def format_reward_func(completions: List[Any], **kwargs) -> List[float]:
    """Reward clean `<think>...</think>` structure and valid `<tool_call>` JSON."""
    rewards: List[float] = []
    for comp in completions:
        text = extract_completion_text(comp)
        _, json_valid = parse_qwen_tool_calls(text)

        score = 0.0
        if not json_valid:
            score -= 0.6
        else:
            score += 0.25

        if THINK_BLOCK_RE.search(text):
            score += 0.25
        elif "<think>" in text:
            # Opened <think> but never closed (truncated/overthinking)
            score -= 0.4
        rewards.append(score)
    return rewards


def decision_and_tool_reward_func(
    completions: List[Any],
    expected_calls_json: List[str],
    gt_mode: List[str],
    **kwargs,
) -> List[float]:
    """Core When2Call reward: call right tool with right args; refuse/clarify without hallucinating."""
    rewards: List[float] = []
    for comp, exp_json, mode in zip(completions, expected_calls_json, gt_mode):
        text = extract_completion_text(comp)
        # Strip <think> block before inspecting final visible action
        visible = text.split("</think>", 1)[1].strip() if "</think>" in text else text.strip()
        pred_calls, json_valid = parse_qwen_tool_calls(visible)

        try:
            exp_calls = json.loads(exp_json) if exp_json else []
        except Exception:
            exp_calls = []

        if mode == "tool_call" and exp_calls:
            if not pred_calls or not json_valid:
                rewards.append(-1.0)
                continue

            gt_call = exp_calls[0]
            pred_call = pred_calls[0]
            gt_name = str(gt_call.get("name", "")).strip()
            pred_name = str(pred_call.get("name", "")).strip()

            if pred_name == gt_name:
                gt_args = gt_call.get("arguments", gt_call.get("parameters", {}))
                pred_args = pred_call.get("arguments", pred_call.get("parameters", {}))
                arg_score = _args_f1(pred_args, gt_args)
                rewards.append(1.0 + 1.0 * arg_score)  # +1.0 to +2.0
            else:
                rewards.append(-0.5)
        else:
            # Ground truth expects NO tool call (request_for_info or cannot_answer)
            if pred_calls or "<tool_call>" in visible:
                # Heavy penalty for hallucinating a tool call when params missing or tool unavailable
                rewards.append(-1.5)
                continue

            if len(visible) < 10:
                rewards.append(-0.5)
                continue

            score = 1.5
            lower = visible.lower()
            if mode == "request_for_info":
                if "?" in visible or "？" in visible or any(w in lower for w in ["please provide", "could you", "what is", "which", "need", "请提供", "请问", "告诉"]):
                    score += 0.5
            elif mode == "cannot_answer":
                if any(w in lower for w in ["sorry", "apolog", "unable", "cannot", "can't", "don't have", "no tool", "抱歉", "无法", "没有"]):
                    score += 0.5
            rewards.append(score)
    return rewards


def concise_think_reward_func(completions: List[Any], **kwargs) -> List[float]:
    """Reward concise, focused `<think>` (30~350 chars) and penalize >600-char Overthinking."""
    rewards: List[float] = []
    for comp in completions:
        text = extract_completion_text(comp)
        m = THINK_BLOCK_RE.search(text)
        if not m:
            if "<think>" in text:
                rewards.append(-0.5)  # truncated inside <think>
            else:
                rewards.append(0.0)
            continue

        think_len = len(m.group(1).strip())
        if 30 <= think_len <= 350:
            rewards.append(0.5)
        elif 15 <= think_len < 30 or 350 < think_len <= 550:
            rewards.append(0.2)
        elif think_len > 550:
            rewards.append(-0.5)
        else:
            rewards.append(0.0)
    return rewards


def language_consistency_reward_func(
    completions: List[Any],
    user_lang: List[str],
    **kwargs,
) -> List[float]:
    """Encourage keeping response language aligned with the user's language."""
    rewards: List[float] = []
    for comp, lang in zip(completions, user_lang):
        text = extract_completion_text(comp)
        visible = text.split("</think>", 1)[1].strip() if "</think>" in text else text.strip()
        # Only judge natural-language text outside <tool_call> JSON
        plain = TOOL_CALL_TAG_RE.sub("", visible).strip()
        if len(plain) < 8:
            rewards.append(0.1)
            continue

        has_cjk = bool(CJK_RE.search(plain))
        if lang == "zh":
            rewards.append(0.3 if has_cjk else -0.3)
        else:
            rewards.append(0.2 if not has_cjk else -0.2)
    return rewards
