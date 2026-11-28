"""Data preparation and validation sampling for directional MT training."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import nllb_runtime as nllb
import numpy as np
import pandas as pd
import torch
from mt_common import (
    FORMOSAN_CODES,
    bool_series,
    is_formosan_to_target,
    language_sampling_probs,
    read_parallel_csv,
    row_type_sampling_probs,
    target_col_for,
)
from mt_metrics import bleu_tokenizer_for, score_translations

DEFAULT_LEXICON_AUGMENTATION_PROBABILITY = 0.2
TOKEN_EDGE_PUNCTUATION = ".,;:!?。，；：！？"


@dataclass(frozen=True)
class BilingualLexicon:
    """Train-only lexeme pairs for one Formosan language and target language."""

    entries: dict[str, frozenset[str]]
    pairs: tuple[tuple[str, str], ...]


def build_lexicon(
    train: pd.DataFrame,
    target_col: str,
) -> dict[str, BilingualLexicon]:
    """Build per-language headword-to-translation maps from train lexeme rows.

    Only explicit standalone lexeme rows from the train split are used. A
    headword must be a single whitespace-delimited token so it can be matched
    in a sentence without alignment.
    """
    if "split" in train.columns:
        train = train[train["split"].astype(str).str.strip().str.casefold().eq("train")]
    lexemes = train[train["row_type"].astype(str).str.strip().str.casefold().eq("lexeme")]
    collected: dict[str, dict[str, set[str]]] = {}
    for language, headword, translation in lexemes[["lang_code", "formosan_sentence", target_col]].itertuples(
        index=False,
        name=None,
    ):
        language = str(language).strip().lower()
        headword = " ".join(str(headword).split())
        translation = " ".join(str(translation).split())
        if not language or not headword or not translation or len(headword.split()) != 1:
            continue
        collected.setdefault(language, {}).setdefault(headword, set()).add(translation)
    return {
        language: BilingualLexicon(
            entries={head: frozenset(translations) for head, translations in sorted(entries.items())},
            pairs=tuple(sorted((head, value) for head, values in entries.items() for value in values)),
        )
        for language, entries in sorted(collected.items())
    }


def _token_core(token: str) -> tuple[int, int]:
    """Return the span of a token without attached sentence punctuation."""
    start = 0
    while start < len(token) and token[start] in TOKEN_EDGE_PUNCTUATION:
        start += 1
    end = len(token)
    while end > start and token[end - 1] in TOKEN_EDGE_PUNCTUATION:
        end -= 1
    return start, end


def _occurrences(text: str, needle: str, *, substring: bool) -> list[int]:
    if substring:
        starts: list[int] = []
        start = text.find(needle)
        while start != -1:
            starts.append(start)
            start = text.find(needle, start + 1)
        return starts
    return [match.start() for match in re.finditer(rf"(?<!\w){re.escape(needle)}(?!\w)", text)]


def substitute_lexicon_pair(
    formosan_text: str,
    target_text: str,
    lexicon: BilingualLexicon | None,
    *,
    target_lang: str,
    probability: float = DEFAULT_LEXICON_AUGMENTATION_PROBABILITY,
    rng=np.random,
) -> tuple[str, str, bool]:
    """Replace one unambiguous Formosan token and its target translation.

    A pair is safe when the headword occurs once in the Formosan text, its
    lexicon translation occurs once in the target, and another lexicon pair
    introduces neither an existing Formosan token nor an existing target string.
    English targets match on word boundaries; Chinese targets match as
    substrings because they have no word spacing.
    """
    if lexicon is None or probability <= 0.0 or not formosan_text.strip() or not target_text.strip():
        return formosan_text, target_text, False
    tokens = list(re.finditer(r"\S+", formosan_text))
    cores = [_token_core(match.group()) for match in tokens]
    core_texts = [match.group()[start:end] for match, (start, end) in zip(tokens, cores, strict=True)]
    substring_target = target_lang == "chinese"
    candidates: list[tuple[int, str, str]] = []
    for index, headword in enumerate(core_texts):
        translations = lexicon.entries.get(headword)
        if not translations or core_texts.count(headword) != 1:
            continue
        for translation in sorted(translations):
            if len(_occurrences(target_text, translation, substring=substring_target)) == 1:
                candidates.append((index, headword, translation))
    source_cores = set(core_texts)
    safe_pairs = [
        (new_headword, new_translation)
        for new_headword, new_translation in lexicon.pairs
        if new_headword not in source_cores
        and not _occurrences(target_text, new_translation, substring=substring_target)
    ]
    candidates = [
        candidate for candidate in candidates if any(pair[1] != candidate[2] for pair in safe_pairs)
    ]
    if not candidates:
        return formosan_text, target_text, False
    if float(rng.random()) >= probability:
        return formosan_text, target_text, False
    token_index, headword, translation = candidates[int(rng.randint(len(candidates)))]
    replacements = [pair for pair in safe_pairs if pair[1] != translation]
    new_headword, new_translation = replacements[int(rng.randint(len(replacements)))]
    span = tokens[token_index]
    prefix, suffix = cores[token_index]
    new_formosan = (
        formosan_text[: span.start()]
        + span.group()[:prefix]
        + new_headword
        + span.group()[suffix:]
        + formosan_text[span.end() :]
    )
    start = _occurrences(target_text, translation, substring=substring_target)[0]
    new_target = target_text[:start] + new_translation + target_text[start + len(translation) :]
    return new_formosan, new_target, True


def augment_batch_lexicon(
    batch: pd.DataFrame,
    *,
    direction: str,
    target_col: str,
    target_lang: str,
    lexicon: BilingualLexicon | None,
    probability: float = DEFAULT_LEXICON_AUGMENTATION_PROBABILITY,
) -> tuple[pd.DataFrame, int]:
    """Apply dictionary substitution to sentence rows and refresh text columns."""
    if lexicon is None or probability <= 0.0 or batch.empty:
        return batch, 0
    output = batch.reset_index(drop=True).copy()
    formosan_values = output["formosan_sentence"].astype(str).tolist()
    target_values = output[target_col].astype(str).tolist()
    row_types = output["row_type"].astype(str).str.strip().str.casefold().tolist()
    substitutions = 0
    for position, (formosan_text, target_text, row_type) in enumerate(
        zip(formosan_values, target_values, row_types, strict=True)
    ):
        if row_type != "sentence":
            continue
        new_formosan, new_target, changed = substitute_lexicon_pair(
            formosan_text,
            target_text,
            lexicon,
            target_lang=target_lang,
            probability=probability,
        )
        if not changed:
            continue
        formosan_values[position] = new_formosan
        target_values[position] = new_target
        substitutions += 1
    if not substitutions:
        return batch, 0
    output["formosan_sentence"] = formosan_values
    output[target_col] = target_values
    if is_formosan_to_target(direction):
        output["src_text"] = formosan_values
        output["tgt_text"] = target_values
    else:
        output["src_text"] = target_values
        output["tgt_text"] = formosan_values
    return output, substitutions


def _load_training_frame(args, tokenizer, runtime, *, input_path, target_col):
    """Read and validate one target-language training CSV."""
    df = read_parallel_csv(
        input_path,
        target_col=target_col,
        columns=["split", "row_id", "row_type", "pivot_origin"],
    )
    if "split" not in df.columns:
        raise SystemExit("Training CSV must have split values train/validate/test.")
    df["split"] = df["split"].astype(str).str.lower()
    if "kindOf" not in df or not df["kindOf"].astype(str).str.lower().eq("standard").all():
        raise SystemExit("Training CSV must contain only kindOf=standard rows")
    if "row_id" not in df or df["row_id"].astype(str).duplicated().any():
        raise SystemExit("Training CSV must contain unique stable row_id values")
    unknown_splits = sorted(set(df["split"]) - {"train", "validate", "test"})
    if unknown_splits:
        raise SystemExit(f"Training CSV has unknown splits: {unknown_splits}")

    train = df[df["split"].eq("train")].copy()
    val = df[df["split"].isin(["validate", "valid", "val"])].copy()
    if train.empty:
        raise SystemExit("No train rows found.")
    if val.empty:
        raise SystemExit("No validation rows found")
    val_mt_eligible = bool_series(
        val["mt_eval_eligible"],
        context="training validation rows:mt_eval_eligible",
    )
    if not val_mt_eligible.all() or val["mt_normalization_confidence"].astype(str).eq("ambiguous").any():
        raise SystemExit("Validation contains MT-ineligible or ambiguous-normalization rows")

    validation_metadata_fallback = {"dialect_fallback_rows": 0}
    training_metadata_fallback = {"dialect_fallback_rows": 0}
    if args.use_tags:
        train, training_metadata_fallback = runtime.normalize_control_metadata(
            train,
            tokenizer,
            mode="oracle",
        )
        val, validation_metadata_fallback = runtime.normalize_control_metadata(
            val,
            tokenizer,
            mode=args.validation_metadata_mode,
        )
    if not val["row_type"].astype(str).eq("sentence").all():
        raise SystemExit("Validation must contain sentence rows only")
    pivot_origin = val.get(
        "pivot_origin",
        pd.Series("original", index=val.index),
    ).astype(str)
    return {
        "df": df,
        "train": train,
        "val": val,
        "pivot_origin": pivot_origin,
        "training_metadata_fallback": training_metadata_fallback,
        "validation_metadata_fallback": validation_metadata_fallback,
        "target_col": target_col,
    }


def _build_direction_units(
    *,
    train: pd.DataFrame,
    val: pd.DataFrame,
    direction: str,
    target_col: str,
    target_lang: str,
    args,
    tokenizer,
    runtime,
    lexicons: dict[str, BilingualLexicon],
    joint: bool,
) -> tuple[dict, dict]:
    """Build training and validation units for one direction."""
    if args.use_tags and args.validate_tags:
        runtime.ensure_source_prefix_tokens(
            tokenizer,
            train,
            direction,
            target_lang=target_lang,
            use_tags=args.use_tags,
        )
        runtime.ensure_source_prefix_tokens(
            tokenizer,
            val,
            direction,
            target_lang=target_lang,
            use_tags=args.use_tags,
        )
    train_units = {}
    val_units = {}
    formosan_is_source = is_formosan_to_target(direction)
    for lang in sorted(train["lang_code"].unique()):
        if lang not in FORMOSAN_CODES:
            continue
        train_sub = train[train["lang_code"].eq(lang)].copy()
        val_sub = val[val["lang_code"].eq(lang)].copy()
        if formosan_is_source:
            train_sub["src_text"] = train_sub["formosan_sentence"].astype(str)
            train_sub["tgt_text"] = train_sub[target_col].astype(str)
            val_sub["src_text"] = val_sub["formosan_sentence"].astype(str)
            val_sub["tgt_text"] = val_sub[target_col].astype(str)
        else:
            train_sub["src_text"] = train_sub[target_col].astype(str)
            train_sub["tgt_text"] = train_sub["formosan_sentence"].astype(str)
            val_sub["src_text"] = val_sub[target_col].astype(str)
            val_sub["tgt_text"] = val_sub["formosan_sentence"].astype(str)
        source_column = "formosan_sentence" if formosan_is_source else target_col
        val_sub["src_text"] = [
            runtime.format_source(
                row,
                str(row[source_column]),
                direction,
                target_lang=target_lang,
                use_tags=args.use_tags,
            )
            for row in val_sub.to_dict(orient="records")
        ]
        task = runtime.task_spec(
            lang,
            direction,
            target_lang=target_lang,
        )
        runtime.validate_task(tokenizer, task)
        normalized_train = train_sub.reset_index(drop=True)
        try:
            sampling_probs = row_type_sampling_probs(
                normalized_train["row_type"],
                args.lexical_row_sampling_weight,
            )
        except ValueError as exc:
            raise SystemExit(f"Cannot construct row sampling for {lang}: {exc}") from exc
        key = f"{direction}:{lang}" if joint else lang
        train_units[key] = {
            "df": normalized_train,
            "row_sampling_probs": np.asarray(sampling_probs, dtype=np.float64),
            "task": task,
            "direction": direction,
            "target_col": target_col,
            "target_lang": target_lang,
            "lexicon": lexicons.get(lang) if lexicons else None,
        }
        if not val_sub.empty:
            val_units[key] = {
                "df": val_sub.reset_index(drop=True),
                "task": task,
                "direction": direction,
                "target_lang": target_lang,
            }
    return train_units, val_units


def _row_type_counts(train_units: dict) -> dict:
    return {
        key: {
            str(row_type): int(count)
            for row_type, count in info["df"]["row_type"].value_counts().sort_index().items()
        }
        for key, info in train_units.items()
    }


def _prepare_single_direction(args, tokenizer, runtime) -> tuple[dict, dict, dict]:
    frame = _load_training_frame(
        args,
        tokenizer,
        runtime,
        input_path=args.input,
        target_col=args.target_col,
    )
    lexicon_enabled = bool(getattr(args, "lexicon_augmentation", False))
    lexicons = build_lexicon(frame["train"], args.target_col) if lexicon_enabled else {}
    train_by_lang, val_by_lang = _build_direction_units(
        train=frame["train"],
        val=frame["val"],
        direction=args.direction,
        target_col=args.target_col,
        target_lang=args.target_lang,
        args=args,
        tokenizer=tokenizer,
        runtime=runtime,
        lexicons=lexicons,
        joint=False,
    )

    if not train_by_lang:
        raise SystemExit("No supported Formosan languages found in train rows.")
    df = frame["df"]
    train = frame["train"]
    val = frame["val"]
    pivot_origin = frame["pivot_origin"]
    report = {
        "input_rows": int(len(df)),
        "train_rows": int(len(train)),
        "validate_rows": int(len(val)),
        "direction": args.direction,
        "model_family": runtime.MODEL_FAMILY,
        "target_lang": args.target_lang,
        "target_col": args.target_col,
        "use_tags": bool(args.use_tags),
        "standard_rows": int(df["kindOf"].astype(str).str.lower().eq("standard").sum()),
        "validation_metadata_fallback": frame["validation_metadata_fallback"],
        "validation_metadata_mode": args.validation_metadata_mode,
        "training_metadata_fallback": frame["training_metadata_fallback"],
        "dialect_tag_dropout": float(args.dialect_tag_dropout),
        "row_type_sampling": {
            "sentence_weight": 1.0,
            "lexical_weight": float(args.lexical_row_sampling_weight),
            "basis": "explicit XML row_type within each selected language",
            "train_by_language": _row_type_counts(train_by_lang),
        },
        "synthetic_train_rows": int(
            train.get(
                "pivot_origin",
                pd.Series("original", index=train.index),
            )
            .astype(str)
            .eq("synthetic")
            .sum()
        ),
        "synthetic_validate_rows": int(pivot_origin.eq("synthetic").sum()),
        "human_validate_rows": int((~pivot_origin.eq("synthetic")).sum()),
        "train_by_language": {key: int(len(value["df"])) for key, value in train_by_lang.items()},
        "validate_by_language": {key: int(len(value["df"])) for key, value in val_by_lang.items()},
    }
    if lexicon_enabled:
        report["lexicon_augmentation"] = {
            "enabled": True,
            "seed": int(args.seed),
            "probability": float(args.lexicon_augmentation_probability),
            "lexicon_source": "train-split lexeme rows only",
            "headwords_by_language": {lang: len(lexicon.entries) for lang, lexicon in lexicons.items()},
            "pairs_by_language": {lang: len(lexicon.pairs) for lang, lexicon in lexicons.items()},
        }
    return train_by_lang, val_by_lang, report


def _prepare_joint_data(args, tokenizer, runtime) -> tuple[dict, dict, dict]:
    if getattr(args, "input_zh", None) is None:
        raise SystemExit("Joint training requires --input-zh with the Chinese-target corpus")
    target_specs = (
        ("english", args.input, args.target_col),
        ("chinese", args.input_zh, target_col_for("chinese")),
    )
    lexicon_enabled = bool(getattr(args, "lexicon_augmentation", False))
    frames = {}
    for target_lang, input_path, target_col in target_specs:
        frames[target_lang] = _load_training_frame(
            args,
            tokenizer,
            runtime,
            input_path=input_path,
            target_col=target_col,
        )
    directions_for_target = {
        "english": ("f2en", "en2f"),
        "chinese": ("f2zh", "zh2f"),
    }
    train_by_lang = {}
    val_by_lang = {}
    lexicons_by_target = {}
    for target_lang, _, target_col in target_specs:
        frame = frames[target_lang]
        lexicons = build_lexicon(frame["train"], target_col) if lexicon_enabled else {}
        lexicons_by_target[target_lang] = lexicons
        for direction in directions_for_target[target_lang]:
            train_units, val_units = _build_direction_units(
                train=frame["train"],
                val=frame["val"],
                direction=direction,
                target_col=target_col,
                target_lang=target_lang,
                args=args,
                tokenizer=tokenizer,
                runtime=runtime,
                lexicons=lexicons,
                joint=True,
            )
            train_by_lang.update(train_units)
            val_by_lang.update(val_units)

    if not train_by_lang:
        raise SystemExit("No supported Formosan languages found in train rows.")
    direction_rows = {}
    for info in train_by_lang.values():
        direction_rows[info["direction"]] = direction_rows.get(info["direction"], 0) + len(info["df"])
    alpha = float(getattr(args, "language_sampling_alpha", 0.5))
    report = {
        "input_rows": int(sum(len(frame["df"]) for frame in frames.values())),
        "train_rows": int(sum(len(frame["train"]) for frame in frames.values())),
        "validate_rows": int(sum(len(frame["val"]) for frame in frames.values())),
        "direction": "joint",
        "directions": [direction for target_lang in ("english", "chinese") for direction in directions_for_target[target_lang]],
        "model_family": runtime.MODEL_FAMILY,
        "target_lang": "joint",
        "target_col": None,
        "target_columns": {target_lang: target_col for target_lang, _, target_col in target_specs},
        "inputs": {target_lang: str(input_path) for target_lang, input_path, _ in target_specs},
        "use_tags": bool(args.use_tags),
        "standard_rows": int(
            sum(frame["df"]["kindOf"].astype(str).str.lower().eq("standard").sum() for frame in frames.values())
        ),
        "validation_metadata_fallback": {
            target_lang: frame["validation_metadata_fallback"] for target_lang, frame in frames.items()
        },
        "validation_metadata_mode": args.validation_metadata_mode,
        "training_metadata_fallback": {
            target_lang: frame["training_metadata_fallback"] for target_lang, frame in frames.items()
        },
        "dialect_tag_dropout": float(args.dialect_tag_dropout),
        "row_type_sampling": {
            "sentence_weight": 1.0,
            "lexical_weight": float(args.lexical_row_sampling_weight),
            "basis": "explicit XML row_type within each selected language and direction",
            "train_by_unit": _row_type_counts(train_by_lang),
        },
        "joint_sampling": {
            "rule": (
                "direction probability proportional to train_rows^alpha; direction-language unit "
                "probability within a direction proportional to train_rows^alpha"
            ),
            "alpha": alpha,
            "direction_rows": direction_rows,
            "direction_probabilities": language_sampling_probs(direction_rows, alpha),
        },
        "synthetic_train_rows": int(
            sum(
                frame["train"]
                .get("pivot_origin", pd.Series("original", index=frame["train"].index))
                .astype(str)
                .eq("synthetic")
                .sum()
                for frame in frames.values()
            )
        ),
        "synthetic_validate_rows": int(
            sum(frame["pivot_origin"].eq("synthetic").sum() for frame in frames.values())
        ),
        "human_validate_rows": int(
            sum((~frame["pivot_origin"].eq("synthetic")).sum() for frame in frames.values())
        ),
        "train_by_unit": {key: int(len(value["df"])) for key, value in train_by_lang.items()},
        "validate_by_unit": {key: int(len(value["df"])) for key, value in val_by_lang.items()},
    }
    if lexicon_enabled:
        report["lexicon_augmentation"] = {
            "enabled": True,
            "seed": int(args.seed),
            "probability": float(args.lexicon_augmentation_probability),
            "lexicon_source": "train-split lexeme rows only",
            "by_target_language": {
                target_lang: {
                    "headwords_by_language": {
                        lang: len(lexicon.entries) for lang, lexicon in lexicons.items()
                    },
                    "pairs_by_language": {
                        lang: len(lexicon.pairs) for lang, lexicon in lexicons.items()
                    },
                }
                for target_lang, lexicons in lexicons_by_target.items()
            },
        }
    return train_by_lang, val_by_lang, report


def prepare_data(
    args,
    tokenizer,
    runtime=nllb,
) -> tuple[dict, dict, dict]:
    if str(getattr(args, "direction", "")).strip().lower() == "joint":
        return _prepare_joint_data(args, tokenizer, runtime)
    return _prepare_single_direction(args, tokenizer, runtime)


def encode_batch(
    tokenizer,
    src_texts,
    tgt_texts,
    task,
    max_length,
    device,
    runtime=nllb,
):
    return runtime.encode_batch(
        tokenizer,
        list(src_texts),
        list(tgt_texts),
        task,
        max_length=max_length,
        device=device,
    )


def collate_encoded_batches(
    batches: list[tuple[dict[str, torch.Tensor], torch.Tensor]],
    *,
    pad_token_id: int,
    pin_memory: bool,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, int]:
    """Pad independently tokenized language chunks into one physical batch."""
    if not batches:
        raise ValueError("Cannot collate an empty training batch")
    row_count = sum(labels.shape[0] for _, labels in batches)
    input_width = max(encoded["input_ids"].shape[1] for encoded, _ in batches)
    label_width = max(labels.shape[1] for _, labels in batches)
    input_ids = torch.full((row_count, input_width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((row_count, input_width), dtype=torch.long)
    labels = torch.full((row_count, label_width), -100, dtype=torch.long)
    offset = 0
    for encoded, chunk_labels in batches:
        rows = chunk_labels.shape[0]
        encoded_width = encoded["input_ids"].shape[1]
        chunk_label_width = chunk_labels.shape[1]
        input_ids[offset : offset + rows, :encoded_width] = encoded["input_ids"]
        attention_mask[offset : offset + rows, :encoded_width] = encoded["attention_mask"]
        labels[offset : offset + rows, :chunk_label_width] = chunk_labels
        offset += rows
    token_count = int((labels != -100).sum())
    encoded = {"input_ids": input_ids, "attention_mask": attention_mask}
    if pin_memory:
        encoded = {key: value.pin_memory() for key, value in encoded.items()}
        labels = labels.pin_memory()
    return encoded, labels, token_count


def move_encoded_batch(
    encoded: dict[str, torch.Tensor],
    labels: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    non_blocking = device.type == "cuda"
    return (
        {key: value.to(device, non_blocking=non_blocking) for key, value in encoded.items()},
        labels.to(device, non_blocking=non_blocking),
    )


def training_source_texts(
    batch: pd.DataFrame,
    *,
    args,
    runtime=nllb,
    direction: str | None = None,
    target_col: str | None = None,
    target_lang: str | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Build training inputs with reproducible dialect-tag dropout."""
    direction = args.direction if direction is None else direction
    target_col = args.target_col if target_col is None else target_col
    target_lang = args.target_lang if target_lang is None else target_lang
    if args.use_tags:
        dialect_mask = np.random.random(len(batch)) < args.dialect_tag_dropout
    else:
        dialect_mask = np.zeros(len(batch), dtype=bool)

    source_column = "formosan_sentence" if is_formosan_to_target(direction) else target_col
    texts: list[str] = []
    for index, row in enumerate(batch.to_dict(orient="records")):
        if dialect_mask[index]:
            row["dialect"] = "default"
        texts.append(
            runtime.format_source(
                row,
                str(row[source_column]),
                direction,
                target_lang=target_lang,
                use_tags=args.use_tags,
            )
        )
    return texts, {"dialect": int(dialect_mask.sum())}


def validation_subset(df: pd.DataFrame, lang: str, args) -> pd.DataFrame:
    """Select one stable validation sample reused by loss and generation metrics."""
    if args.eval_samples > 0 and len(df) > args.eval_samples:
        return df.sample(args.eval_samples, random_state=args.seed + sum(map(ord, lang))).sort_index()
    return df


def validation_sample_manifest(val_by_lang: dict, args) -> dict:
    """Record exactly which validation rows drive checkpoint selection."""
    rows = {}
    for lang, info in sorted(val_by_lang.items()):
        subset = validation_subset(info["df"], lang, args)
        rows[lang] = [
            {
                "row_id": str(row.get("row_id", index)),
                "source": str(row.get("source", "")),
            }
            for index, row in subset.iterrows()
        ]
    return {
        "seed": args.seed,
        "maximum_rows_per_language": args.eval_samples,
        "selection": "pandas.DataFrame.sample with stable per-language seed, then original index order",
        "rows": rows,
    }


def validation_length_order(df: pd.DataFrame) -> list[int]:
    """Return a stable short-to-long order to reduce validation padding."""
    sources = df["src_text"].astype(str).tolist()
    targets = df["tgt_text"].astype(str).tolist()
    return sorted(
        range(len(df)),
        key=lambda index: (
            max(len(sources[index]), len(targets[index])),
            len(sources[index]),
            index,
        ),
    )


@torch.inference_mode()
def evaluate_loss(
    model,
    tokenizer,
    val_by_lang,
    args,
    device,
    runtime=nllb,
) -> dict:
    model.eval()
    lang_losses = {}
    total_loss = 0.0
    total_tokens = 0
    for lang, info in sorted(val_by_lang.items()):
        df = validation_subset(info["df"], lang, args)
        df = df.iloc[validation_length_order(df)]
        lang_loss = 0.0
        lang_tokens = 0
        for start in range(0, len(df), args.eval_batch_size):
            batch = df.iloc[start : start + args.eval_batch_size]
            enc, labels = encode_batch(
                tokenizer,
                batch["src_text"].tolist(),
                batch["tgt_text"].tolist(),
                info["task"],
                args.max_length,
                device,
                runtime,
            )
            outputs = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=labels)
            tokens = int((labels != -100).sum().item())
            lang_loss += float(outputs.loss.item()) * max(tokens, 1)
            lang_tokens += max(tokens, 1)
        if lang_tokens:
            lang_losses[lang] = lang_loss / lang_tokens
            total_loss += lang_loss
            total_tokens += lang_tokens
    mean_loss = total_loss / max(total_tokens, 1)
    model.train()
    return {
        "mean_token_loss": float(mean_loss),
        "ppl": float(math.exp(mean_loss) if mean_loss < 50 else float("inf")),
        "by_language": {key: float(value) for key, value in lang_losses.items()},
    }


@torch.inference_mode()
def evaluate_generation(
    model,
    tokenizer,
    val_by_lang,
    args,
    device,
    runtime=nllb,
) -> dict:
    training_use_cache = getattr(model.config, "use_cache", None)
    if training_use_cache is not None:
        model.config.use_cache = True
    model.eval()
    hypotheses: list[str] = []
    references: list[str] = []
    sources: list[str] = []
    by_language: dict[str, dict] = {}
    by_direction: dict[str, dict[str, list[str]]] = {}
    bleu_tokenize = bleu_tokenizer_for(args.direction)
    unit_directions = {str(info.get("direction", args.direction)) for info in val_by_lang.values()}
    for lang, info in sorted(val_by_lang.items()):
        unit_direction = str(info.get("direction", args.direction))
        unit_bleu_tokenize = bleu_tokenizer_for(unit_direction)
        df = validation_subset(info["df"], lang, args)
        order = validation_length_order(df)
        sorted_df = df.iloc[order]
        sorted_hypotheses: list[str] = []
        lang_references = df["tgt_text"].astype(str).tolist()
        lang_sources = df["src_text"].astype(str).tolist()
        task = info["task"]
        for start in range(0, len(sorted_df), args.generation_batch_size):
            batch = sorted_df.iloc[start : start + args.generation_batch_size]
            sorted_hypotheses.extend(
                runtime.generate_batch(
                    model,
                    tokenizer,
                    batch["src_text"].astype(str).tolist(),
                    task,
                    max_length=args.max_length,
                    max_new_tokens=args.validation_max_new_tokens,
                    min_new_tokens=1,
                    num_beams=args.validation_beam,
                    no_repeat_ngram_size=0,
                    repetition_penalty=1.0,
                    length_penalty=1.0,
                    device=device,
                )
            )
        lang_hypotheses = [""] * len(df)
        for sorted_index, original_index in enumerate(order):
            lang_hypotheses[original_index] = sorted_hypotheses[sorted_index]
        by_language[lang] = {"samples": len(df)} | score_translations(
            lang_hypotheses,
            lang_references,
            sources=lang_sources,
            bleu_tokenize=unit_bleu_tokenize,
        )
        direction_rows = by_direction.setdefault(
            unit_direction,
            {"hypotheses": [], "references": [], "sources": []},
        )
        direction_rows["hypotheses"].extend(lang_hypotheses)
        direction_rows["references"].extend(lang_references)
        direction_rows["sources"].extend(lang_sources)
        hypotheses.extend(lang_hypotheses)
        references.extend(lang_references)
        sources.extend(lang_sources)
    if training_use_cache is not None:
        model.config.use_cache = training_use_cache
    model.train()
    if len(unit_directions) == 1:
        return {
            "samples": len(hypotheses),
            "bleu_tokenize": bleu_tokenize,
            "global": score_translations(
                hypotheses,
                references,
                sources=sources,
                bleu_tokenize=bleu_tokenize,
            ),
            "by_language": by_language,
        }
    by_direction_scores = {
        direction: {
            "samples": len(rows["hypotheses"]),
            **score_translations(
                rows["hypotheses"],
                rows["references"],
                sources=rows["sources"],
                bleu_tokenize=bleu_tokenizer_for(direction),
            ),
        }
        for direction, rows in sorted(by_direction.items())
    }
    metric_keys = [
        key
        for key, value in next(iter(by_direction_scores.values())).items()
        if key != "samples" and isinstance(value, (int, float))
    ]
    return {
        "samples": len(hypotheses),
        "bleu_tokenize": "mixed",
        "global": {
            "samples": len(hypotheses),
            "aggregation": "macro_by_direction",
            **{
                key: float(np.mean([scores[key] for scores in by_direction_scores.values()]))
                for key in metric_keys
            },
        },
        "by_language": by_language,
        "by_direction": by_direction_scores,
    }
