#!/usr/bin/env python3
"""Filter and export monolingual Formosan sentences after the hard split.

Extraction records every standard-tier sentence with no Chinese or English
translation. This stage applies the source-side pair rules, deduplicates the
text, and removes sentences that appear in validation or test. It runs only
after the hard split exists, so the exported file carries no held-out text.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from corpus_quality import (
    exact_key,
    monolingual_quality_reason,
    normalize_text,
)
from pipeline_common import (
    atomic_write_json,
    load_pipeline_config,
    read_csv_or_columnar,
    sha256_file,
    utc_now,
    write_csv_atomic,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "formosan_mt_experiments" / "scripts"))
from mt_common import normalize_text as exposure_key  # noqa: E402

EVAL_SPLITS = {"validate", "test"}
TARGET_COLUMNS = {
    "target_text",
    "target_lang",
    "translation_index",
    "translation_kind",
    "translation_version",
}
REQUIRED_COLUMNS = {
    "row_id",
    "lang_code",
    "formosan_sentence",
    "formosan_mt_standard",
    "source",
    "row_type",
    "kindOf",
    "standard_namespace",
    "mt_normalization_status",
    "mt_standard_profile",
    "mt_standard_profile_sha256",
}


def read_csv(path: Path) -> pd.DataFrame:
    try:
        frame = read_csv_or_columnar(
            path,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            encoding="utf-8-sig",
        )
    except Exception as exc:
        raise SystemExit(f"Cannot read {path}: {exc}") from exc
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise SystemExit(f"{path} is missing required columns: {missing}")
    return frame


def evaluation_keys(split_root: Path) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Return normalized Formosan text held out by any tier of either target."""
    splits = load_pipeline_config()["splits"]
    headline = splits["headline_tier"]
    keys: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    for short, target in (("en", "english"), ("zh", "chinese")):
        counts[target] = 0
        for tier in (headline, splits["heldout_source_tier"]["tier"]):
            path = split_root / f"splits_{short}_v1" / f"big_corpus_{short}_{tier}.csv"
            if not path.is_file():
                if tier != headline:
                    continue
                raise SystemExit(
                    f"Monolingual export requires the {target} hard split: {path}"
                )
            frame = read_csv_or_columnar(
                path,
                columns=["lang_code", "formosan_sentence", "split"],
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                encoding="utf-8-sig",
            )
            held_out = frame["split"].astype(str).str.strip().str.lower().isin(EVAL_SPLITS)
            for language, text in zip(
                frame.loc[held_out, "lang_code"].astype(str),
                frame.loc[held_out, "formosan_sentence"].astype(str),
                strict=True,
            ):
                code = language.strip().lower()
                key = exposure_key(text)
                if code and key:
                    keys.setdefault(code, set()).add(key)
            counts[target] += int(held_out.sum())
    return keys, counts


def export_language(
    raw_path: Path,
    output_path: Path,
    eval_keys: set[str],
    *,
    keep_redactions: bool,
    max_units_per_side: int,
) -> dict[str, object]:
    frame = read_csv(raw_path)
    languages = sorted(
        {str(value).strip().lower() for value in frame["lang_code"]}
    )
    if frame.empty:
        fallback = raw_path.stem.removeprefix("monolingual_").strip().lower()
        languages = [fallback] if fallback else []
    if len(languages) != 1 or not languages[0]:
        raise SystemExit(
            f"{raw_path} must contain exactly one Formosan language, found {languages}"
        )
    language = languages[0]
    output_columns = [
        column for column in frame.columns if column not in TARGET_COLUMNS
    ]
    for column in ("formosan_raw", "formosan_transformations", "duplicate_group_size"):
        if column not in output_columns:
            output_columns.append(column)

    accepted_rows: list[dict[str, object]] = []
    accepted_keys: list[str] = []
    reason_counts_by_row: Counter[str] = Counter()
    eval_overlap = 0
    for source_row in frame.to_dict("records"):
        normalized = normalize_text(source_row["formosan_sentence"])
        row = dict(source_row)
        row["formosan_raw"] = str(source_row["formosan_sentence"])
        row["formosan_transformations"] = "|".join(normalized.transformations)
        row["formosan_sentence"] = normalized.text
        status = str(row["mt_normalization_status"]).strip().lower()
        if status != "accepted":
            detail = str(row.get("mt_normalization_reason") or "").strip() or status or "missing"
            reason_counts_by_row[f"quarantine:mt_standard:{detail}"] += 1
            continue
        if row["formosan_sentence"] != str(row["formosan_mt_standard"]):
            reason_counts_by_row["quarantine:mt_standard_alias_mismatch"] += 1
            continue
        reason = monolingual_quality_reason(
            row["formosan_sentence"],
            keep_redactions=keep_redactions,
            max_units_per_side=max_units_per_side,
        )
        if reason:
            disposition = "rejected" if reason in {
                "empty_source",
                "source_artifact_marker",
                "source_annotation_marker",
                "missing_translation_marker",
                "empty_or_punctuation_only",
                "redaction_placeholder",
                "presentation_scaffolding",
            } else "quarantine"
            reason_counts_by_row[f"{disposition}:{reason}"] += 1
            continue
        if exposure_key(row["formosan_sentence"]) in eval_keys:
            eval_overlap += 1
            continue
        accepted_rows.append(row)
        accepted_keys.append(exact_key(row["formosan_sentence"]))

    kept: list[dict[str, object]] = []
    group_sizes = Counter(accepted_keys)
    seen: set[str] = set()
    duplicate_rows = 0
    for row, key in zip(accepted_rows, accepted_keys, strict=True):
        if key in seen:
            duplicate_rows += 1
            continue
        seen.add(key)
        row["duplicate_group_size"] = group_sizes[key]
        kept.append(row)

    output = pd.DataFrame(kept, columns=output_columns)
    write_csv_atomic(output, output_path)
    report = {
        "schema_version": 1,
        "created_at": utc_now(),
        "language": language,
        "input": str(raw_path),
        "input_sha256": sha256_file(raw_path),
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "initial_rows": len(frame),
        "accepted_rows": len(accepted_rows),
        "duplicate_rows": duplicate_rows,
        "eval_overlap_rows": eval_overlap,
        "output_rows": len(kept),
        "reason_counts": dict(sorted(reason_counts_by_row.items())),
        "eval_exclusion_applied": True,
        "eval_splits": sorted(EVAL_SPLITS),
        "eval_keys": len(eval_keys),
        "complete": True,
    }
    if len(kept) + duplicate_rows + eval_overlap + sum(
        count for key, count in reason_counts_by_row.items() if key.startswith(("rejected:", "quarantine:"))
    ) != len(frame):
        raise SystemExit(f"Row-conservation failure while exporting {raw_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export train-only monolingual Formosan sentences after the hard split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--keep-redactions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = args.raw_dir.expanduser().resolve()
    split_root = args.split_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    config = load_pipeline_config()
    keys_by_language, source_counts = evaluation_keys(split_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    languages: dict[str, dict[str, object]] = {}
    for raw_path in sorted(raw_dir.glob("monolingual_*.csv")):
        code = raw_path.stem.removeprefix("monolingual_")
        report = export_language(
            raw_path,
            output_dir / f"monolingual_{code}.csv",
            keys_by_language.get(code, set()),
            keep_redactions=args.keep_redactions,
            max_units_per_side=config["cleaning"]["max_training_units_per_side"],
        )
        languages[code] = report
    manifest_path = args.manifest or output_dir / "monolingual_export.json"
    atomic_write_json(
        manifest_path,
        {
            "schema_version": 1,
            "created_at": utc_now(),
            "split_root": str(split_root),
            "evaluation_rows": source_counts,
            "languages": languages,
            "rows": sum(int(report["output_rows"]) for report in languages.values()),
            "eval_exclusion_applied": True,
            "complete": True,
        },
    )
    print(f"Monolingual sentences: {sum(int(report['output_rows']) for report in languages.values()):,}")
    print(f"Monolingual export manifest: {manifest_path}")


if __name__ == "__main__":
    main()
