#!/usr/bin/env python3
"""Evaluate one directional checkpoint with realistic metadata controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import milmmt_runtime as milmmt
import nllb_runtime as nllb
import numpy as np
import pandas as pd
import torch
from experiment_config import (
    DEFAULT_PROFILE,
    load_profile,
    manifest_contains_hash,
    profile_record,
    sha256_file,
    stable_hash,
)
from mt_common import (
    FORMOSAN_CODES,
    bool_series,
    direction_choices,
    is_formosan_to_target,
    normalize_target_language,
    read_parallel_csv,
    source_corpus,
    target_col_for,
    target_language_from_direction,
    target_units,
    write_json,
)
from mt_metrics import (
    MIN_SOURCE_SEGMENTS,
    SentenceStatistics,
    bleu_tokenizer_for,
    bootstrap_confidence_intervals,
    finalize_hypotheses,
    headline_metric,
    length_bin,
    long_sentence_report,
    macro_average,
    macro_report,
    mbr_select,
    sentence_statistics,
)
from tqdm.auto import tqdm

LOAD_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def runtime_for(profile: dict):
    return {
        "nllb": nllb,
        "milmmt": milmmt,
    }[profile["model_family"]]


def read_complete_manifest(path: Path, label: str) -> dict:
    if not path.is_file():
        raise SystemExit(f"Missing {label}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Malformed {label} {path}: {exc}") from exc
    if value.get("complete") is not True:
        raise SystemExit(f"Incomplete {label}: {path}")
    return value


def validate_evaluation_contract(
    args: argparse.Namespace,
    profile: dict,
) -> dict[str, object]:
    input_hash = sha256_file(args.input)
    corpus = read_complete_manifest(
        args.corpus_manifest,
        "corpus manifest",
    )
    validation = read_complete_manifest(
        args.validation_report,
        "corpus validation report",
    )
    run_contract = read_complete_manifest(
        args.run_contract,
        "training run contract",
    )
    if not manifest_contains_hash(corpus, input_hash):
        raise SystemExit("Evaluation CSV checksum is absent from corpus manifest")
    if validation.get("input_sha256") != input_hash:
        raise SystemExit("Validation report does not match evaluation CSV")
    if (
        run_contract.get("input", {}).get("sha256") != input_hash
        or run_contract.get("recipe_id") != profile["recipe_id"]
        or run_contract.get("model_family") != profile["model_family"]
        or run_contract.get("model_variant") != profile["model_variant"]
        or run_contract.get("profile", {}).get("sha256") != profile_record(args.profile)["sha256"]
        or run_contract.get("mt_standardization") != profile["mt_standardization"]
    ):
        raise SystemExit("Training run contract does not match evaluation inputs")
    checkpoint_metadata_path = args.model / "experiment_metadata.json"
    if not checkpoint_metadata_path.is_file():
        raise SystemExit(f"Checkpoint has no experiment metadata: {checkpoint_metadata_path}")
    checkpoint_metadata = json.loads(checkpoint_metadata_path.read_text(encoding="utf-8"))
    if checkpoint_metadata.get("run_contract_sha256") != stable_hash(run_contract):
        raise SystemExit("Checkpoint was not created under the supplied run contract")
    return {
        "input_sha256": input_hash,
        "corpus_manifest_sha256": sha256_file(args.corpus_manifest),
        "validation_report_sha256": sha256_file(args.validation_report),
        "run_contract_sha256": stable_hash(run_contract),
        "checkpoint_metadata_sha256": sha256_file(checkpoint_metadata_path),
    }


DECODING_FIXED_OPTIONS = (
    "beam",
    "max_length",
    "max_new_tokens",
    "min_new_tokens",
    "no_repeat_ngram_size",
    "repetition_penalty",
)


def fixed_decoding_options(args: argparse.Namespace) -> dict[str, object]:
    """Decoding options that tuning holds constant."""
    return {name: getattr(args, name) for name in DECODING_FIXED_OPTIONS}


def apply_decoding_config(
    args: argparse.Namespace,
    profile: dict,
    contract: dict[str, object],
) -> dict[str, object]:
    """Load validation-tuned decoding settings into args and describe them for the report."""
    config = json.loads(args.decoding_config.read_text(encoding="utf-8"))
    if config.get("kind") != "decoding_tuning" or config.get("complete") is not True:
        raise SystemExit(f"Not a complete decoding tuning file: {args.decoding_config}")
    if config.get("split") != "validate":
        raise SystemExit("Decoding settings must be tuned on the validation split")
    if config.get("direction") != args.direction:
        raise SystemExit(f"Decoding config was tuned for {config.get('direction')}, not {args.direction}")
    for key in ("input_sha256", "run_contract_sha256", "checkpoint_metadata_sha256"):
        if config.get("contract", {}).get(key) != contract[key]:
            raise SystemExit(f"Decoding config does not match this evaluation ({key} differs)")
    if config.get("fixed_options") != fixed_decoding_options(args):
        raise SystemExit("Decoding config was tuned with different fixed decoding options")
    if args.length_penalty != profile["generation_defaults"]["length_penalty"]:
        raise SystemExit("--length-penalty conflicts with --decoding-config; the config sets it")
    chosen = config["chosen"]
    args.length_penalty = chosen["length_penalty"]
    args.mbr_candidates = chosen["mbr_candidates"]
    return {
        "source": "validation_tuned",
        "config": str(args.decoding_config),
        "config_sha256": sha256_file(args.decoding_config),
        "tuned_split": config["split"],
        "length_penalty": args.length_penalty,
        "mbr_candidates": args.mbr_candidates,
    }


def lexical_units(text: object, is_chinese: bool) -> list[str]:
    if is_chinese:
        return [character for character in str(text) if not character.isspace()]
    return str(text).casefold().split()


def word_oov_rates(
    full: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    direction: str,
    target_col: str,
    target_lang: str,
) -> pd.Series:
    train = full[full["split"].astype(str).str.lower().eq("train")]
    column = "formosan_sentence" if is_formosan_to_target(direction) else target_col
    is_chinese = column == target_col and target_lang == "chinese"
    vocabularies: dict[str, set[str]] = {}
    for language, subset in train.groupby("lang_code"):
        vocabulary: set[str] = set()
        for text in subset[column].astype(str):
            vocabulary.update(lexical_units(text, is_chinese=is_chinese))
        vocabularies[str(language)] = vocabulary
    rates = []
    for _, row in evaluation.iterrows():
        units = lexical_units(
            row[column],
            is_chinese=is_chinese,
        )
        vocabulary = vocabularies.get(
            str(row["lang_code"]),
            set(),
        )
        rates.append(sum(unit not in vocabulary for unit in units) / max(len(units), 1))
    return pd.Series(rates, index=evaluation.index)


def formosan_fragmentation(
    tokenizer,
    evaluation: pd.DataFrame,
) -> pd.Series:
    values = []
    for text in evaluation["formosan_sentence"].astype(str):
        words = [word for word in text.split() if word]
        pieces = sum(len(tokenizer.tokenize(word)) for word in words)
        values.append(pieces / max(len(words), 1))
    return pd.Series(values, index=evaluation.index)


def metadata_frame(
    evaluation: pd.DataFrame,
    tokenizer,
    *,
    mode: str,
    runtime=nllb,
) -> tuple[pd.DataFrame, dict[str, int]]:
    return runtime.normalize_control_metadata(
        evaluation,
        tokenizer,
        mode=mode,
    )


@torch.no_grad()
def generate(
    tokenizer,
    model,
    texts: list[str],
    *,
    task,
    device: torch.device,
    args: argparse.Namespace,
    description: str,
    runtime=nllb,
) -> list[str] | list[list[str]]:
    """Generate one output per text, or args.mbr_candidates beam candidates per text."""
    candidates = args.mbr_candidates
    order = np.argsort([-len(text) for text in texts])
    restore = np.argsort(order)
    sorted_texts = [texts[index] for index in order]
    outputs: list = []
    progress = tqdm(
        total=len(texts),
        desc=description,
        unit="example",
        dynamic_ncols=True,
    )
    for start in range(0, len(sorted_texts), args.batch_size):
        batch = sorted_texts[start : start + args.batch_size]
        generated = runtime.generate_batch(
                model,
                tokenizer,
                batch,
                task,
                max_length=args.max_length,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                num_beams=max(args.beam, candidates),
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                repetition_penalty=args.repetition_penalty,
                length_penalty=args.length_penalty,
                device=device,
                num_return_sequences=candidates,
            )
        if candidates > 1:
            generated = [generated[i : i + candidates] for i in range(0, len(generated), candidates)]
        outputs.extend(generated)
        progress.update(len(batch))
    progress.close()
    return [outputs[index] for index in restore]


def generate_mode(
    evaluation: pd.DataFrame,
    tokenizer,
    model,
    *,
    mode: str,
    device: torch.device,
    args: argparse.Namespace,
    runtime=nllb,
) -> tuple[pd.Series, dict[str, int]]:
    metadata, fallback = metadata_frame(
        evaluation,
        tokenizer,
        mode=mode,
        runtime=runtime,
    )
    if args.validate_tags:
        runtime.ensure_source_prefix_tokens(
            tokenizer,
            metadata,
            args.direction,
            target_lang=args.target_lang,
            use_tags=args.use_tags,
        )
    hypotheses = pd.Series("", index=evaluation.index, dtype="object")
    for language, subset in metadata.groupby(
        "lang_code",
        sort=True,
    ):
        if language not in FORMOSAN_CODES:
            continue
        task = runtime.task_spec(
            language,
            args.direction,
            target_lang=args.target_lang,
        )
        runtime.validate_task(tokenizer, task)
        if is_formosan_to_target(args.direction):
            source_column = "formosan_sentence"
        else:
            source_column = args.target_col
        source = [
            runtime.format_source(
                row,
                str(row[source_column]),
                args.direction,
                target_lang=args.target_lang,
                use_tags=args.use_tags,
            )
            for row in subset.to_dict(orient="records")
        ]
        generated = generate(
            tokenizer,
            model,
            source,
            task=task,
            device=device,
            args=args,
            description=f"{language} {args.direction} {mode}",
            runtime=runtime,
        )
        if args.mbr_candidates > 1:
            hypotheses.loc[subset.index] = [
                mbr_select(finalize_hypotheses(candidates, args.direction)) for candidates in generated
            ]
        else:
            hypotheses.loc[subset.index] = finalize_hypotheses(generated, args.direction)
    return hypotheses, fallback


def group_scores(
    predictions: pd.DataFrame,
    group_column: str,
    statistics: SentenceStatistics,
) -> dict[str, dict[str, object]]:
    """Score each group from the shared sentence statistics."""
    positions = predictions.reset_index(drop=True).groupby(group_column, dropna=False).indices
    return {
        str(name): {"samples": len(rows), **statistics.score(rows)}
        for name, rows in positions.items()
    }


def score_predictions(
    predictions: pd.DataFrame,
    modes: list[str],
    *,
    lowercase: bool,
    bleu_tokenize: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, object]:
    """Return every metric section of the evaluation report.

    Each metadata mode is tokenized once. Slices, the macro averages, the
    long-sentence summary, and the bootstrap intervals all reuse the default
    mode's sentence statistics.
    """
    mode_statistics = {
        mode: sentence_statistics(
            predictions[f"hyp_{mode}"].tolist(),
            predictions["ref"].tolist(),
            sources=predictions["src"].tolist(),
            lowercase=lowercase,
            bleu_tokenize=bleu_tokenize,
        )
        for mode in modes
    }
    statistics = mode_statistics["default"]
    languages = predictions["lang_code"].tolist()
    sources = predictions["source_corpus"].astype(str).tolist()
    confidence: dict[str, object] = {"status": "skipped", "samples": 0, "seed": bootstrap_seed}
    if bootstrap_samples > 0:
        confidence = {
            "status": "complete",
            "stratification": "language",
            **bootstrap_confidence_intervals(
                statistics,
                strata=languages,
                samples=bootstrap_samples,
                seed=bootstrap_seed,
            ),
        }
    # Languages share dialect names such as Eastern and Southern.
    by_dialect = predictions.assign(
        language_dialect=predictions["lang_code"].astype(str) + "/" + predictions["dialect"].astype(str)
    )
    return {
        "global": {"samples": len(predictions), **statistics.score()},
        "macro_by_language": macro_average(statistics, languages),
        "macro_by_source_corpus": macro_report(
            statistics,
            sources,
            min_stratum_size=MIN_SOURCE_SEGMENTS,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        ),
        "metadata_modes": {
            mode: {"samples": len(predictions), **values.score()} for mode, values in mode_statistics.items()
        },
        # Scores for the other modes, such as "oracle", where the prompt names each row's dialect.
        "by_metadata_mode": {
            mode: {
                "macro_by_language": macro_average(values, languages),
                "by_language": group_scores(predictions, "lang_code", values),
                "by_dialect": group_scores(by_dialect, "language_dialect", values),
            }
            for mode, values in mode_statistics.items()
            if mode != "default"
        },
        "bootstrap_95_ci": confidence,
        "by_language": group_scores(predictions, "lang_code", statistics),
        "by_source_corpus": group_scores(predictions, "source_corpus", statistics),
        "by_dialect": group_scores(by_dialect, "language_dialect", statistics),
        "by_length_bin": group_scores(predictions, "length_bin", statistics),
        "long_sentences": long_sentence_report(
            statistics,
            predictions["length_bin"].tolist(),
            languages,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        ),
    }


def parse_args(
    extra_arguments=None,
    *,
    output_csv: bool = True,
) -> tuple[argparse.Namespace, dict]:
    """Parse evaluation options; tune_decoding.py adds its own through extra_arguments."""
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument(
        "--profile",
        type=Path,
        default=DEFAULT_PROFILE,
    )
    known, _ = preliminary.parse_known_args()
    profile = load_profile(known.profile)
    defaults = profile["generation_defaults"]
    parser = argparse.ArgumentParser(parents=[preliminary])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--run-contract", type=Path, required=True)
    if output_csv:
        parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--target-lang",
        choices=["english", "chinese"],
        required=True,
    )
    parser.add_argument("--target-col")
    parser.add_argument(
        "--direction",
        choices=direction_choices(),
        required=True,
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["test", "validate"],
    )
    parser.add_argument(
        "--use-tags",
        action=argparse.BooleanOptionalAction,
        default=bool(profile["training_defaults"].get("use_tags", True)),
    )
    parser.add_argument(
        "--validate-tags",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--max-length",
        type=int,
        default=defaults["max_length"],
    )
    parser.add_argument("--beam", type=int, default=defaults["beam"])
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=defaults["max_new_tokens"],
    )
    parser.add_argument(
        "--min-new-tokens",
        type=int,
        default=defaults["min_new_tokens"],
    )
    parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=defaults["no_repeat_ngram_size"],
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=defaults["repetition_penalty"],
    )
    parser.add_argument(
        "--length-penalty",
        type=float,
        default=defaults["length_penalty"],
    )
    parser.add_argument(
        "--metadata-modes",
        default=",".join(defaults["metadata_modes"]),
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=defaults["bootstrap_samples"],
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=defaults["bootstrap_seed"],
    )
    parser.add_argument("--limit-per-lang", type=int, default=0)
    parser.add_argument(
        "--decoding-config",
        type=Path,
        help="Decoding settings chosen on validation data by tune_decoding.py.",
    )
    parser.set_defaults(mbr_candidates=1)
    if extra_arguments is not None:
        extra_arguments(parser)
    parser.add_argument("--lowercase-bleu", action="store_true")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
    )
    parser.add_argument(
        "--load-dtype",
        choices=sorted(LOAD_DTYPES),
        default=profile["training_defaults"].get(
            "load_dtype",
            "fp32",
        ),
    )
    args = parser.parse_args()
    args.profile = known.profile
    return args, profile


def resolve_target(args: argparse.Namespace) -> None:
    args.target_lang = normalize_target_language(
        args.target_lang,
        args.target_col,
    )
    args.target_col = args.target_col or target_col_for(args.target_lang)
    if (
        target_language_from_direction(
            args.direction,
            args.target_lang,
        )
        != args.target_lang
    ):
        raise SystemExit(f"Direction {args.direction} does not target {args.target_lang}")


def load_evaluation_rows(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the full corpus and the checked rows of the requested split."""
    full = read_parallel_csv(
        args.input,
        target_col=args.target_col,
        columns=["split", "row_id", "row_type", "pivot_origin", "eval_tier"],
    )
    if "source_corpus" not in full:
        full["source_corpus"] = full["source"].map(source_corpus)
    if "kindOf" not in full or not full["kindOf"].astype(str).str.lower().eq("standard").all():
        raise SystemExit("Evaluation input contains non-standard rows")
    evaluation = full[full["split"].astype(str).str.lower().eq(args.split)].copy()
    if evaluation.empty:
        raise SystemExit(f"No rows with split={args.split}")
    if not evaluation["row_type"].astype(str).eq("sentence").all():
        raise SystemExit("Evaluation rows must be sentence pairs")
    if (
        not bool_series(
            evaluation["mt_eval_eligible"],
            context="evaluation rows:mt_eval_eligible",
        ).all()
        or evaluation["mt_normalization_confidence"].astype(str).eq("ambiguous").any()
    ):
        raise SystemExit("Evaluation contains MT-ineligible or ambiguous-normalization rows")
    if args.limit_per_lang > 0:
        evaluation = pd.concat(
            [
                group.sample(
                    min(len(group), args.limit_per_lang),
                    random_state=17,
                )
                for _, group in evaluation.groupby(
                    "lang_code",
                    sort=False,
                )
            ]
        ).sort_index()
    return full, evaluation


def load_model(args: argparse.Namespace, runtime) -> tuple[object, object, torch.device]:
    tokenizer = runtime.load_tokenizer(args.tokenizer)
    model = runtime.load_model(
        args.model,
        dtype=LOAD_DTYPES[args.load_dtype],
    )
    runtime.configure_model(model, tokenizer)
    runtime.validate_model_tokenizer(model, tokenizer)
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    model.to(device).eval()
    return tokenizer, model, device


def main() -> None:
    args, profile = parse_args()
    runtime = runtime_for(profile)
    resolve_target(args)
    modes = [value.strip().lower() for value in args.metadata_modes.split(",") if value.strip()]
    if not args.use_tags:
        modes = ["default"]
    if not modes or set(modes) - {"default", "oracle"}:
        raise SystemExit("--metadata-modes must contain default and/or oracle")
    if "default" not in modes:
        raise SystemExit("Headline evaluation requires default metadata mode")
    contract = validate_evaluation_contract(args, profile)
    decoding = None
    if args.decoding_config:
        decoding = apply_decoding_config(args, profile, contract)

    full, evaluation = load_evaluation_rows(args)
    tokenizer, model, device = load_model(args, runtime)

    evaluation["_src_oov_rate"] = word_oov_rates(
        full,
        evaluation,
        direction=args.direction,
        target_col=args.target_col,
        target_lang=args.target_lang,
    )
    evaluation["_formosan_pieces_per_word"] = formosan_fragmentation(tokenizer, evaluation)
    mode_hypotheses: dict[str, pd.Series] = {}
    metadata_fallbacks: dict[str, dict[str, int]] = {}
    for mode in modes:
        hypotheses, fallback = generate_mode(
            evaluation,
            tokenizer,
            model,
            mode=mode,
            device=device,
            args=args,
            runtime=runtime,
        )
        mode_hypotheses[mode] = hypotheses
        metadata_fallbacks[mode] = fallback

    if is_formosan_to_target(args.direction):
        source = evaluation["formosan_sentence"].astype(str)
        reference = evaluation[args.target_col].astype(str)
    else:
        source = evaluation[args.target_col].astype(str)
        reference = evaluation["formosan_sentence"].astype(str)
    predictions = pd.DataFrame(
        {
            "row_id": evaluation["row_id"].astype(str),
            "lang_code": evaluation["lang_code"].astype(str),
            "direction": args.direction,
            "eval_tier": evaluation.get("eval_tier", ""),
            "source_corpus": evaluation["source_corpus"].astype(str),
            "source": evaluation["source"].astype(str),
            "dialect": evaluation["dialect"].astype(str),
            "pivot_origin": evaluation.get("pivot_origin", "original"),
            "src": source,
            "ref": reference,
            "hyp": mode_hypotheses["default"],
            "src_oov_rate": evaluation["_src_oov_rate"],
            "formosan_pieces_per_word": evaluation["_formosan_pieces_per_word"],
        },
        index=evaluation.index,
    )
    for mode, hypotheses in mode_hypotheses.items():
        predictions[f"hyp_{mode}"] = hypotheses
    formosan_is_source = is_formosan_to_target(args.direction)
    predictions["src_tokens"] = [
        target_units(text, "formosan" if formosan_is_source else args.target_lang) for text in predictions["src"]
    ]
    predictions["ref_tokens"] = [
        target_units(text, args.target_lang if formosan_is_source else "formosan") for text in predictions["ref"]
    ]
    predictions["length_bin"] = predictions["src_tokens"].map(length_bin)
    bleu_tokenize = bleu_tokenizer_for(args.direction)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_csv, index=False)
    print(f"predictions: {args.output_csv}")

    metrics = {
        "schema_version": 5,
        "complete": True,
        "profile": profile_record(args.profile),
        "mt_standardization": profile["mt_standardization"],
        "model_family": runtime.MODEL_FAMILY,
        "model_variant": profile["model_variant"],
        "contract": contract,
        "input": str(args.input),
        "model": str(args.model),
        "tokenizer": str(args.tokenizer),
        "direction": args.direction,
        "target_lang": args.target_lang,
        "bleu_tokenize": bleu_tokenize,
        "headline_metric": headline_metric(args.direction),
        "lowercase_bleu": args.lowercase_bleu,
        "split": args.split,
        "samples": len(predictions),
        "headline_metadata_mode": "default",
        "metadata_fallbacks": metadata_fallbacks,
        **({"decoding": decoding} if decoding else {}),
        **score_predictions(
            predictions,
            modes,
            lowercase=args.lowercase_bleu,
            bleu_tokenize=bleu_tokenize,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        ),
    }
    write_json(args.output_json, metrics)
    print(json.dumps({"global": metrics["global"], "macro_by_language": metrics["macro_by_language"]}, indent=2))
    print(f"metrics: {args.output_json}")


if __name__ == "__main__":
    main()
