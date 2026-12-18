"""Dataset loading and chat-template formatting utilities for SFT."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from datasets import Dataset, DatasetDict, load_dataset


def load_sft_datasets(
    dataset_path: str,
    tokenizer,
    eval_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[Dataset, Dataset | None]:
    """Load a local JSON/JSONL file or a Hugging Face dataset and format to `text`.

    Expected schema per row:
      - `messages`: list of `{"role": ..., "content": ...}` dicts (recommended), OR
      - `text`: pre-formatted string.
    """
    path = Path(dataset_path)
    if path.exists():
        raw = load_dataset("json", data_files=str(path), split="train")
    else:
        loaded = load_dataset(dataset_path)
        if isinstance(loaded, DatasetDict):
            raw = loaded["train"]
        else:
            raw = loaded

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
