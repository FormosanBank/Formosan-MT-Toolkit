#!/usr/bin/env python3
"""Add stratified confidence intervals to a completed evaluation report.

This also fills the source-balanced macro and long-sentence sections, so a
report scored with zero bootstrap samples gains all of its intervals here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from mt_common import write_json
from mt_metrics import (
    MIN_SOURCE_SEGMENTS,
    bootstrap_confidence_intervals,
    long_sentence_report,
    macro_report,
    sentence_statistics,
)

REQUIRED_COLUMNS = {"hyp_default", "ref", "lang_code", "source_corpus", "length_bin"}
OPTIONAL_COLUMNS = {"src"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples <= 0:
        raise SystemExit("--samples must be positive")
    if not args.predictions.is_file() or not args.metrics.is_file():
        raise SystemExit("Predictions and metrics files must exist")

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    if metrics.get("complete") is not True:
        raise SystemExit("Headline evaluation is not complete")
    predictions = pd.read_csv(
        args.predictions,
        usecols=lambda name: name in REQUIRED_COLUMNS | OPTIONAL_COLUMNS,
        dtype=str,
        keep_default_na=False,
    )
    missing = REQUIRED_COLUMNS - set(predictions.columns)
    if missing:
        raise SystemExit("Predictions are missing columns: " + ", ".join(sorted(missing)))
    if len(predictions) != int(metrics.get("samples", -1)):
        raise SystemExit("Prediction count does not match metrics report")

    statistics = sentence_statistics(
        predictions["hyp_default"].tolist(),
        predictions["ref"].tolist(),
        sources=predictions["src"].tolist() if "src" in predictions else None,
        lowercase=bool(metrics.get("lowercase_bleu", False)),
        bleu_tokenize=str(metrics.get("bleu_tokenize") or "13a"),
    )
    languages = predictions["lang_code"].tolist()
    metrics["bootstrap_95_ci"] = {
        "status": "complete",
        "stratification": "language",
        **bootstrap_confidence_intervals(
            statistics,
            strata=languages,
            samples=args.samples,
            seed=args.seed,
        ),
    }
    metrics["macro_by_source_corpus"] = macro_report(
        statistics,
        predictions["source_corpus"].tolist(),
        min_stratum_size=MIN_SOURCE_SEGMENTS,
        samples=args.samples,
        seed=args.seed,
    )
    metrics["long_sentences"] = long_sentence_report(
        statistics,
        predictions["length_bin"].tolist(),
        languages,
        samples=args.samples,
        seed=args.seed,
    )
    write_json(args.metrics, metrics)
    print(f"bootstrap metrics: {args.metrics}")


if __name__ == "__main__":
    main()
