"""Dataset loading, multi-source mixing, Qwen2.5 tool-call normalization, and Assistant-Only Loss masking."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import Dataset, DatasetDict, load_dataset

HCNOTE_SYSTEM_PROMPT = (
    "你是一个专业的中文智能体（Agent）助手。请根据用户指令判断是否需要调用工具；"
    "如需调用，请严格输出标准 <tool_call> 工具调用指令；如参数缺失或无需工具，请直接回复用户。"
)


def _safe_json_loads(val: Any) -> Any:
    if not isinstance(val, str):
        return val
    try:
        return json.loads(val)
    except Exception:
        return val


def _normalize_tool_calls(raw_calls: Any) -> List[Dict[str, Any]]:
    """Convert raw tool_calls entries into Qwen2.5 chat_template-compatible format."""
    if not raw_calls:
        return []
    if isinstance(raw_calls, str):
        raw_calls = _safe_json_loads(raw_calls)
    if not isinstance(raw_calls, list):
        return []

    normalized: List[Dict[str, Any]] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not name:
            continue
        raw_args = fn.get("arguments")
        if raw_args is None:
            raw_args = fn.get("parameters", {})
        parsed_args = _safe_json_loads(raw_args)
        if not isinstance(parsed_args, dict):
            parsed_args = {"value": parsed_args} if parsed_args is not None else {}
        normalized.append(
            {
                "type": "function",
                "function": {
                    "name": str(name),
                    "arguments": parsed_args,
                },
            }
        )
    return normalized


def _normalize_hcnote_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalize `hcnote/agent_tool_call_sft_250k` (instruction/input/output) -> messages."""
    instruction = (row.get("instruction") or "").strip()
    extra_input = (row.get("input") or "").strip()
    output = (row.get("output") or "").strip()
    if not instruction or not output:
        return None

    user_content = f"{instruction}\n\n补充信息：{extra_input}" if extra_input else instruction
    parsed_output = _safe_json_loads(output)

    tool_calls = []
    if isinstance(parsed_output, list) and parsed_output and isinstance(parsed_output[0], dict) and "name" in parsed_output[0]:
        tool_calls = _normalize_tool_calls(parsed_output)
    elif isinstance(parsed_output, dict) and "name" in parsed_output:
        tool_calls = _normalize_tool_calls([parsed_output])

    if tool_calls:
        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": tool_calls}
    else:
        assistant_msg = {"role": "assistant", "content": output}

    return {
        "messages": [
            {"role": "system", "content": HCNOTE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            assistant_msg,
        ],
        "tools": None,
        "source": "hcnote",
    }


def _normalize_toolmind_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalize `Nanbeige/ToolMind` (conversations + tools) -> sanitized messages + tools."""
    convs = row.get("conversations") or row.get("messages")
    if not isinstance(convs, list) or len(convs) < 2:
        return None

    messages: List[Dict[str, Any]] = []
    has_assistant = False
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = turn.get("content")
        content_str = "" if content is None else (content if isinstance(content, str) else json.dumps(content, ensure_ascii=False))

        msg: Dict[str, Any] = {"role": role, "content": content_str}
        if role == "assistant":
            tc = _normalize_tool_calls(turn.get("tool_calls"))
            if tc:
                msg["tool_calls"] = tc
            if content_str.strip() or tc:
                has_assistant = True
        messages.append(msg)

    if not has_assistant or len(messages) < 2:
        return None

    raw_tools = _safe_json_loads(row.get("tools"))
    tools = raw_tools if isinstance(raw_tools, list) and len(raw_tools) > 0 else None

    return {
        "messages": messages,
        "tools": tools,
        "source": "toolmind",
    }


def _load_one_source(spec: Dict[str, Any], seed: int) -> List[Dict[str, Any]]:
    """Stream or load one HF/local dataset source, sample max_samples, and normalize."""
    name = spec["name"]
    config = spec.get("config")
    split = spec.get("split", "train")
    fmt = spec.get("format", "auto")
    max_samples = spec.get("max_samples")
    streaming = bool(spec.get("streaming", True))
    shuffle_buffer = int(spec.get("shuffle_buffer", 5000))

    print(f"[Data] Loading {name} (config={config}, split={split}, max_samples={max_samples}, streaming={streaming})...")

    path = Path(name)
    if path.exists():
        ds = load_dataset("json", data_files=str(path), split="train")
        streaming = False
    else:
        load_kwargs: Dict[str, Any] = {"split": split, "streaming": streaming}
        if config:
            ds = load_dataset(name, config, **load_kwargs)
        else:
            ds = load_dataset(name, **load_kwargs)

    if streaming:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    else:
        ds = ds.shuffle(seed=seed)

    records: List[Dict[str, Any]] = []
    for row in ds:
        if fmt == "hcnote_alpaca":
            norm = _normalize_hcnote_row(row)
        elif fmt == "toolmind":
            norm = _normalize_toolmind_row(row)
        elif "messages" in row and row["messages"] is not None:
            norm = {"messages": row["messages"], "tools": row.get("tools"), "source": name}
        elif "instruction" in row and "output" in row:
            norm = _normalize_hcnote_row(row)
        elif "conversations" in row:
            norm = _normalize_toolmind_row(row)
        else:
            norm = None

        if norm is not None:
            records.append(norm)
            if max_samples and len(records) >= int(max_samples):
                break

    print(f"[Data] Collected {len(records)} normalized samples from {name} ({split})")
    return records


def _format_record_to_text(record: Dict[str, Any], tokenizer) -> Optional[str]:
    """Render a normalized `{messages, tools}` record with the model's chat template."""
    if "text" in record and record["text"] and not record.get("messages"):
        return record["text"]

    messages = record.get("messages")
    tools = record.get("tools")
    if not messages:
        return None

    try:
        if tools:
            return tokenizer.apply_chat_template(
                messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=False,
            )
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        # Fallback if a specific tool schema triggers a Jinja edge case
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            return None


def mask_qwen_assistant_labels(
    input_ids: List[int],
    im_start_id: int,
    im_end_id: int,
    assistant_header_ids: List[int],
) -> List[int]:
    """Mask all tokens to -100 except `<|im_start|>assistant\\n ... <|im_end|>` spans.

    Works across single-turn and multi-turn Qwen2.5 tool-calling conversations.
    """
    n = len(input_ids)
    labels = [-100] * n
    hdr_len = len(assistant_header_ids)

    i = 0
    while i < n:
        if input_ids[i] == im_start_id:
            start_hdr = i + 1
            if start_hdr + hdr_len <= n and input_ids[start_hdr : start_hdr + hdr_len] == assistant_header_ids:
                content_start = start_hdr + hdr_len
                j = content_start
                while j < n and input_ids[j] != im_end_id:
                    labels[j] = input_ids[j]
                    j += 1
                if j < n and input_ids[j] == im_end_id:
                    labels[j] = input_ids[j]  # train model to predict <|im_end|>
                    i = j + 1
                    continue
                break
        i += 1
    return labels


def tokenize_with_assistant_mask(
    texts: List[str],
    tokenizer,
    max_seq_length: int,
) -> Dataset:
    """Tokenize rendered chat texts and build assistant-only `labels`."""
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assistant_header_ids = tokenizer.encode("assistant\n", add_special_tokens=False)

    use_qwen_mask = (
        isinstance(im_start_id, int)
        and im_start_id >= 0
        and isinstance(im_end_id, int)
        and im_end_id >= 0
        and len(assistant_header_ids) > 0
    )

    all_input_ids: List[List[int]] = []
    all_attention_mask: List[List[int]] = []
    all_labels: List[List[int]] = []

    skipped_long = 0
    skipped_empty = 0
    total_tokens = 0
    supervised_tokens = 0

    for text in texts:
        enc = tokenizer(text, add_special_tokens=False, truncation=False)
        ids = enc["input_ids"]
        if len(ids) > max_seq_length:
            # Drop extreme outliers that would cut off assistant tool_calls mid-JSON
            if len(ids) > int(max_seq_length * 1.5):
                skipped_long += 1
                continue
            ids = ids[:max_seq_length]

        if use_qwen_mask:
            labels = mask_qwen_assistant_labels(ids, im_start_id, im_end_id, assistant_header_ids)
        else:
            labels = list(ids)

        sup = sum(1 for x in labels if x != -100)
        if sup == 0:
            skipped_empty += 1
            continue

        total_tokens += len(ids)
        supervised_tokens += sup
        all_input_ids.append(ids)
        all_attention_mask.append([1] * len(ids))
        all_labels.append(labels)

    ratio = (100.0 * supervised_tokens / total_tokens) if total_tokens else 0.0
    print(
        f"[Mask] Tokenized {len(all_input_ids)} samples "
        f"(skipped_long={skipped_long}, skipped_no_target={skipped_empty}) | "
        f"Assistant-only supervised tokens: {ratio:.1f}%"
    )
    return Dataset.from_dict(
        {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "labels": all_labels,
        }
    )


def prepare_mixed_records(
    cfg: Dict[str, Any],
    drive_dir: str,
) -> List[Dict[str, Any]]:
    """Load/mix configured sources, with optional Drive JSONL cache for zero re-download."""
    seed = int(cfg["training"].get("seed", 42))
    cache_rel = cfg.get("prepared_dataset_cache")
    cache_path = (Path(drive_dir) / cache_rel) if cache_rel else None

    if cache_path and cache_path.exists():
        print(f"[Cache] 检测到云盘已缓存的混合数据集，直接秒加载：{cache_path}")
        records = []
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        print(f"[Cache] 已加载 {len(records)} 条缓存样本")
        return records

    all_records: List[Dict[str, Any]] = []
    for idx, spec in enumerate(cfg["datasets"]):
        all_records.extend(_load_one_source(spec, seed=seed + idx))

    rng = random.Random(seed)
    rng.shuffle(all_records)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            for rec in all_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[Cache] 混合数据集已持久化保存到云盘：{cache_path} ({len(all_records)} 条)")

    return all_records


def load_sft_datasets_from_config(
    cfg: Dict[str, Any],
    tokenizer,
    drive_dir: str,
) -> Tuple[Dataset, Optional[Dataset]]:
    """Unified entry supporting both Day 01 single `dataset_path` and Day 02 `datasets` mixture."""
    eval_ratio = float(cfg.get("eval_ratio", 0.1))
    seed = int(cfg["training"].get("seed", 42))
    max_seq_length = int(cfg.get("max_seq_length", 2048))
    assistant_only = bool(cfg.get("assistant_only_loss", False))

    if "datasets" in cfg and cfg["datasets"]:
        records = prepare_mixed_records(cfg, drive_dir)
        texts: List[str] = []
        failed = 0
        for rec in records:
            txt = _format_record_to_text(rec, tokenizer)
            if txt:
                texts.append(txt)
            else:
                failed += 1
        if failed:
            print(f"[Data] Skipped {failed} unformattable samples")

        if assistant_only:
            formatted = tokenize_with_assistant_mask(texts, tokenizer, max_seq_length)
        else:
            formatted = Dataset.from_dict({"text": texts})

        if eval_ratio > 0 and len(formatted) >= 20:
            split = formatted.train_test_split(test_size=eval_ratio, seed=seed)
            return split["train"], split["test"]
        return formatted, None

    # Day 01 backward-compatible path
    return load_sft_datasets(
        dataset_path=cfg["dataset_path"],
        tokenizer=tokenizer,
        eval_ratio=eval_ratio,
        seed=seed,
    )


def load_sft_datasets(
    dataset_path: str,
    tokenizer,
    eval_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[Dataset, Optional[Dataset]]:
    """Load a local JSON/JSONL file or a Hugging Face dataset and format to `text`."""
    path = Path(dataset_path)
    if path.exists():
        raw = load_dataset("json", data_files=str(path), split="train")
    else:
        loaded = load_dataset(dataset_path)
        raw = loaded["train"] if isinstance(loaded, DatasetDict) else loaded

    def _format_example(example):
        if "messages" in example and example["messages"] is not None:
            text = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
            return {"text": text}
        if "text" in example:
            return {"text": example["text"]}
        raise ValueError(
            f"Unsupported dataset columns: {list(example.keys())}. "
            "Expected 'messages' or 'text'."
        )

    formatted = raw.map(_format_example, remove_columns=raw.column_names)

    if eval_ratio and eval_ratio > 0 and len(formatted) >= 10:
        split = formatted.train_test_split(test_size=eval_ratio, seed=seed)
        return split["train"], split["test"]

    return formatted, None
