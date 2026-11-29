#!/usr/bin/env python3
"""Independently validate a release MT corpus and its control tags."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import nllb_runtime as nllb
import pandas as pd
from experiment_config import (
    load_corpus_pipeline_config,
    profile_record,
    sha256_file,
)
from mt_common import (
    PARALLEL_CORE_COLUMNS,
    normalize_target_language,
    read_parallel_csv,
    target_col_for,
    write_json,
)
from split_cli import parse_validation_args
from validation_policy import (
    REQUIRED_PROVENANCE,
    validate_heldout_sources,
    validate_provenance,
    validate_splits,
)

SPLIT_VALIDATION_COLUMNS = {
    *PARALLEL_CORE_COLUMNS,
    "row_id",
    "row_type",
    "xml_unit_context",
    "split",
    "pivot_origin",
    "variant_of",
    "translation_kind",
}


def validate_tags(
    frame: pd.DataFrame,
    tokenizer_dir: Path,
    direction: str,
    target_lang: str,
) -> dict[str, object]:
    tokenizer = nllb.load_tokenizer(tokenizer_dir)
    tags: set[str] = set()
    for _, row in frame.iterrows():
        tags.update(
            nllb.source_prefix(
                row,
                direction,
                target_lang=target_lang,
                use_tags=True,
            ).split()
        )
    bad = []
    for token in sorted(tags):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if (
            token_id == tokenizer.unk_token_id
            or tokenizer.convert_ids_to_tokens(token_id) != token
        ):
            bad.append(token)
    return {
        "ok": not bad,
        "model_family": nllb.MODEL_FAMILY,
        "direction": direction,
        "checked_tags": len(tags),
        "bad_tags": bad,
    }


def main() -> None:
    args = parse_validation_args()
    target_lang = normalize_target_language(
        args.target_lang,
        args.target_col,
    )
    target_col = args.target_col or target_col_for(target_lang)
    optional_columns: set[str] = set()
    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if "variant_of" in header:
        optional_columns.add("variant_of")
    frame = read_parallel_csv(
        args.input,
        target_col=target_col,
        columns=sorted(
            REQUIRED_PROVENANCE
            | {"split", "pivot_origin", "translation_kind"}
            | optional_columns
        ),
    )
    if "split" not in frame:
        raise SystemExit("Input must have a split column")

    provenance = validate_provenance(frame)
    validation_columns = [
        column
        for column in frame.columns
        if column in SPLIT_VALIDATION_COLUMNS or column == target_col
    ]
    frame = frame.loc[:, validation_columns].copy()
    split_report = None
    heldout_report = None
    if args.split_report and args.heldout_source_report:
        raise SystemExit(
            "Use either --split-report or --heldout-source-report, not both"
        )
    if args.split_report:
        try:
            split_report = json.loads(args.split_report.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Cannot read split report {args.split_report}: {exc}") from exc
    if args.heldout_source_report:
        try:
            heldout_report = json.loads(
                args.heldout_source_report.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(
                "Cannot read held-out source report "
                f"{args.heldout_source_report}: {exc}"
            ) from exc
        withheld_sources = heldout_report.get("withheld_sources")
        if not isinstance(withheld_sources, dict) or not withheld_sources:
            raise SystemExit(
                "Held-out source report "
                f"{args.heldout_source_report} has no withheld_sources"
            )
        heldout_policy = load_corpus_pipeline_config()["splits"][
            "heldout_source_tier"
        ]
        split_validation = None
        heldout_validation = validate_heldout_sources(
            frame,
            target_col=target_col,
            withheld_sources=withheld_sources,
            min_source_human_sentence_pairs=heldout_policy[
                "min_source_human_sentence_pairs"
            ],
            max_source_human_sentence_fraction=heldout_policy[
                "max_source_human_sentence_fraction"
            ],
            ngram_threshold=args.ngram_jaccard_threshold,
            min_formosan_tokens=args.min_formosan_tokens,
            min_target_tokens=args.min_target_tokens,
            min_combined_tokens=args.min_combined_tokens,
            min_punctuated_combined_tokens=args.min_punctuated_combined_tokens,
            max_eval_units_per_side=args.max_eval_units_per_side,
        )
    else:
        heldout_validation = None
        split_validation = validate_splits(
            frame,
            target_col=target_col,
            min_test_ratio=args.min_test_ratio,
            min_validate_ratio=args.min_validate_ratio,
            min_test_rows=args.min_test_rows,
            min_validate_rows=args.min_validate_rows,
            ngram_threshold=args.ngram_jaccard_threshold,
            min_formosan_tokens=args.min_formosan_tokens,
            min_target_tokens=args.min_target_tokens,
            min_combined_tokens=args.min_combined_tokens,
            min_punctuated_combined_tokens=args.min_punctuated_combined_tokens,
            max_eval_units_per_side=args.max_eval_units_per_side,
            source_ratio_tolerance=args.source_ratio_tolerance,
            require_human_eval=args.require_human_eval,
            require_document_holdout=args.require_document_holdout_report,
            split_report=split_report,
        )
    report: dict[str, object] = {
        "schema_version": 3,
        "complete": bool(
            provenance["ok"]
            and (
                heldout_validation["ok"]
                if heldout_validation is not None
                else split_validation["ok"]
            )
        ),
        "input": str(args.input),
        "input_sha256": sha256_file(args.input),
        "target_language": target_lang,
        "target_column": target_col,
        "profile": profile_record(args.profile),
        "split_report": (
            {
                "path": str(args.split_report),
                "sha256": sha256_file(args.split_report),
            }
            if args.split_report
            else None
        ),
        "heldout_source_report": (
            {
                "path": str(args.heldout_source_report),
                "sha256": sha256_file(args.heldout_source_report),
            }
            if args.heldout_source_report
            else None
        ),
        "rows": len(frame),
        "provenance_validation": provenance,
    }
    if heldout_validation is not None:
        report["heldout_source_validation"] = heldout_validation
    else:
        report["split_validation"] = split_validation
    if args.tokenizer or args.direction:
        if not args.tokenizer or not args.direction:
            raise SystemExit("--tokenizer and --direction must be provided together")
        report["tag_validation"] = validate_tags(
            frame,
            args.tokenizer,
            args.direction,
            target_lang,
        )
        report["complete"] = bool(
            report["complete"]
            and report["tag_validation"]["ok"]
        )
    if args.report:
        write_json(args.report, report)
    if heldout_validation is not None:
        leakage = heldout_validation["train_evaluation"]
        print(
            "Held-out source validation: "
            f"{'PASS' if report['complete'] else 'FAIL'} "
            f"({len(frame):,} rows, {target_lang})"
        )
        print(
            "  withheld source rows outside test: "
            f"train={heldout_validation['withheld_source_train_rows']:,}, "
            f"validate={heldout_validation['withheld_source_validate_rows']:,}"
        )
        print(
            "  non-withheld test rows: "
            f"{heldout_validation['non_withheld_test_rows']:,}"
        )
        print(
            "  missing withheld sources: "
            f"{len(heldout_validation['missing_withheld_sources']):,}"
        )
        print(
            "  source size violations: "
            f"{sum(len(rows) for rows in heldout_validation['source_size_violations'].values()):,}"
        )
        print(
            "  eval rows: "
            f"synthetic={heldout_validation['synthetic_eval_rows']:,}, "
            f"lexical-like={heldout_validation['lexical_like_eval_rows']:,}"
        )
    else:
        leakage = split_validation["train_evaluation"]
        print(
            f"Corpus validation: {'PASS' if report['complete'] else 'FAIL'} "
            f"({len(frame):,} rows, {target_lang})"
        )
        print(
            "  eval: "
            f"synthetic={split_validation['synthetic_eval_rows']:,}, "
            f"variants={split_validation['variant_eval_rows']:,}, "
            f"variant-base-in-eval={split_validation['variant_base_eval_rows']:,}, "
            f"lexical-like={split_validation['lexical_like_eval_rows']:,}, "
            f"gloss={split_validation['gloss_translation_rows'] + split_validation['annotation_gloss_rows']:,}, "
            f"malformed={split_validation['malformed_escaping_rows']:,}, "
            f"language-mismatch={split_validation['target_language_mismatch_rows']:,}, "
            f"language-uncertain-eval={split_validation['uncertain_target_language_eval_rows']:,}, "
            f"unbalanced-eval={split_validation['unbalanced_target_eval_rows']:,}, "
            f"lexical-quality={split_validation['lexical_quality_rows']:,}"
        )
        print(
            "  ratio failures: "
            f"languages={len(split_validation['ratio_failures']):,}, "
            "sources="
            f"{sum(len(rows) for rows in split_validation['source_ratio_failures'].values()):,}"
        )
    print(
        "  train/eval conflicts: "
        f"exact={sum(leakage['exact_overlap'].values()):,}, "
        f"skeleton={sum(leakage['skeleton_overlap'].values()):,}, "
        f"one-edit={sum(leakage['one_edit_conflicting_rows'].values()):,}, "
        f"char-ngram={sum(leakage['character_ngram_conflicting_rows'].values()):,}"
    )
    if args.report:
        print(f"  report: {args.report}")
    if not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
