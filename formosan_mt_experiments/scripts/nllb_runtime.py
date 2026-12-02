#!/usr/bin/env python3
"""NLLB runtime controls for directional Formosan machine translation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import pandas as pd
import torch
from mt_common import (
    build_prefix,
    get_lid,
    is_formosan_to_target,
    safe_tag_value,
    target_lid_for,
)
from transformers import AutoModelForSeq2SeqLM, NllbTokenizer

MODEL_FAMILY = "nllb"


@dataclass(frozen=True)
class TaskSpec:
    """NLLB language IDs for one Formosan language and direction."""

    language: str
    source_lid: str
    target_lid: str


def token_id(tokenizer, token: str) -> int:
    value = int(tokenizer.convert_tokens_to_ids(token))
    if value == tokenizer.unk_token_id:
        raise SystemExit(f"Required token {token!r} maps to <unk>; load the matching setup artifacts.")
    if tokenizer.convert_ids_to_tokens(value) != token:
        raise SystemExit(f"Required token {token!r} does not round-trip through the tokenizer.")
    return value


def token_exists(tokenizer, token: str) -> bool:
    value = int(tokenizer.convert_tokens_to_ids(token))
    return value != tokenizer.unk_token_id and tokenizer.convert_ids_to_tokens(value) == token


def normalize_control_metadata(
    frame: pd.DataFrame,
    tokenizer,
    *,
    mode: str = "oracle",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace held-out metadata that has no setup token with stable defaults."""
    if mode not in {"default", "oracle"}:
        raise ValueError(f"Unsupported metadata mode: {mode}")
    output = frame.copy()
    if mode == "default":
        output["dialect"] = "default"
        return output, {"dialect_fallback_rows": len(output)}

    def values(column: str, default: str) -> pd.Series:
        if column not in output:
            return pd.Series(default, index=output.index, dtype="object")
        return output[column].map(lambda value: default if pd.isna(value) or not str(value).strip() else str(value))

    dialects = values("dialect", "default")
    dialect_available = {
        value: token_exists(tokenizer, f"<dialect_{safe_tag_value(value)}>") for value in dialects.unique()
    }
    dialect_missing = ~dialects.map(dialect_available)
    output["dialect"] = dialects.mask(dialect_missing, "default")
    return output, {"dialect_fallback_rows": int(dialect_missing.sum())}


def load_tokenizer(path: Path):
    return NllbTokenizer.from_pretrained(path, use_fast=False)


def load_model(path: Path, *, dtype: torch.dtype):
    return AutoModelForSeq2SeqLM.from_pretrained(
        path,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )


def task_spec(
    language: str,
    direction: str,
    *,
    target_lang: str,
) -> TaskSpec:
    major_lid = target_lid_for(target_lang)
    if is_formosan_to_target(direction):
        return TaskSpec(
            language=language,
            source_lid=get_lid(language),
            target_lid=major_lid,
        )
    return TaskSpec(
        language=language,
        source_lid=major_lid,
        target_lid=get_lid(language),
    )


def source_prefix(
    row: Mapping,
    direction: str,
    *,
    target_lang: str,
    use_tags: bool,
) -> str:
    if not use_tags:
        return ""
    return build_prefix(row, direction, target_lang=target_lang)


def format_source(
    row: Mapping,
    source_text: str,
    direction: str,
    *,
    target_lang: str,
    use_tags: bool,
) -> str:
    prefix = source_prefix(
        row,
        direction,
        target_lang=target_lang,
        use_tags=use_tags,
    )
    return f"{prefix} {source_text}".strip()


def ensure_source_prefix_tokens(
    tokenizer,
    frame: pd.DataFrame,
    direction: str,
    *,
    target_lang: str,
    use_tags: bool,
) -> None:
    metadata = pd.DataFrame(index=frame.index)
    metadata["lang_code"] = frame["lang_code"].astype(str)
    metadata["dialect"] = frame["dialect"].astype(str) if "dialect" in frame else "default"
    needed = {
        token
        for row in metadata.drop_duplicates().to_dict(orient="records")
        for token in source_prefix(
            row,
            direction,
            target_lang=target_lang,
            use_tags=use_tags,
        ).split()
    }
    bad: list[str] = []
    for token in sorted(needed):
        try:
            token_id(tokenizer, token)
        except SystemExit:
            bad.append(token)
    if bad:
        raise SystemExit(
            f"NLLB source-control tokens are not single tokenizer tokens. First missing/broken tags: {bad[:30]}"
        )


def prepare_source(tokenizer, task: TaskSpec) -> None:
    tokenizer.src_lang = task.source_lid


def prepare_target(tokenizer, task: TaskSpec) -> None:
    tokenizer.tgt_lang = task.target_lid


def generation_kwargs(tokenizer, task: TaskSpec) -> dict[str, int]:
    return {
        "forced_bos_token_id": token_id(tokenizer, task.target_lid),
        "decoder_start_token_id": int(tokenizer.eos_token_id),
        "eos_token_id": int(tokenizer.eos_token_id),
        "pad_token_id": int(tokenizer.pad_token_id),
    }


def configure_model(model, tokenizer) -> None:
    model.config.decoder_start_token_id = tokenizer.eos_token_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.decoder_start_token_id = tokenizer.eos_token_id


def validate_model_tokenizer(model, tokenizer) -> None:
    if len(tokenizer) != model.get_input_embeddings().num_embeddings:
        raise SystemExit("Tokenizer and model vocabulary sizes differ; load matching setup artifacts.")


def validate_task(tokenizer, task: TaskSpec) -> None:
    token_id(tokenizer, task.source_lid)
    token_id(tokenizer, task.target_lid)


def encode_batch(
    tokenizer,
    source_texts: list[str],
    target_texts: list[str],
    task: TaskSpec,
    *,
    max_length: int,
    device: torch.device | None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    prepare_source(tokenizer, task)
    encoded = tokenizer(
        source_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        pad_to_multiple_of=8,
        return_attention_mask=True,
        return_token_type_ids=False,
    )
    prepare_target(tokenizer, task)
    labels = tokenizer(
        text_target=target_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        pad_to_multiple_of=8,
        return_attention_mask=False,
        return_token_type_ids=False,
    )["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100
    if device is None:
        return dict(encoded), labels
    return (
        {key: value.to(device) for key, value in encoded.items()},
        labels.to(device),
    )


@torch.no_grad()
def generate_batch(
    model,
    tokenizer,
    source_texts: list[str],
    task: TaskSpec,
    *,
    max_length: int,
    max_new_tokens: int,
    min_new_tokens: int,
    num_beams: int,
    no_repeat_ngram_size: int,
    repetition_penalty: float,
    length_penalty: float,
    device: torch.device,
    num_return_sequences: int = 1,
) -> list[str]:
    """Decode a batch; with num_return_sequences above 1, each source's candidates are consecutive."""
    prepare_source(tokenizer, task)
    encoded = tokenizer(
        source_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        pad_to_multiple_of=8,
        return_token_type_ids=False,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    generated = model.generate(
        **encoded,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repetition_penalty=repetition_penalty,
        length_penalty=length_penalty,
        num_return_sequences=num_return_sequences,
        **generation_kwargs(tokenizer, task),
    )
    return tokenizer.batch_decode(generated, skip_special_tokens=True)
