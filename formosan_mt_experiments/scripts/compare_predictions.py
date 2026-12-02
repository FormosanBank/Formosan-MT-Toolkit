#!/usr/bin/env python3
"""Test whether one system beats another on the same test set.

Both inputs are ``predictions.csv`` files written by ``evaluate_directional.py``
for the same corpus and direction. The report gives each metric's difference,
its confidence interval, and a paired bootstrap p-value for the pooled corpus,
the macro average over languages, the source-balanced macro average, the
long-sentence slice, and every language. It also labels the size of each
headline difference (chrF++, or chrF2 for f2zh) and warns about small test slices.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from mt_common import write_json
from mt_metrics import (
    METRIC_NAMES,
    MIN_SOURCE_SEGMENTS,
    TOP_LENGTH_BIN,
    SentenceStatistics,
    bleu_tokenizer_for,
    headline_metric,
    paired_bootstrap_comparison,
    sentence_statistics,
)

# Kocmi et al. 2024, "Navigating the Metrics Maze: Reconciling Score Magnitudes
# and Accuracies": over 6,530 system pairs, chrF needs a difference of about
# 1.6 for 80% agreement with human rankings and about 3.1 for 90%. They measured
# chrF; the rounded bounds below apply it to chrF++ and chrF2.
NOISE_BELOW = 1.0
LARGE_ABOVE = 3.0
MIN_SEGMENTS = 500

REQUIRED_COLUMNS = ["row_id", "lang_code", "direction", "ref", "hyp_default", "source_corpus", "length_bin"]


def read_predictions(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, usecols=REQUIRED_COLUMNS, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read predictions {path}: {exc}") from exc
    if frame.empty or frame["row_id"].duplicated().any():
        raise SystemExit(f"Predictions need unique row_id values: {path}")
    return frame.sort_values("row_id", kind="stable").reset_index(drop=True)


def paired_predictions(baseline_path: Path, system_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both systems in the same row order and refuse mismatched test sets."""
    baseline = read_predictions(baseline_path)
    system = read_predictions(system_path)
    shared = ["row_id", "lang_code", "direction", "ref"]
    if len(baseline) != len(system) or not baseline[shared].equals(system[shared]):
        raise SystemExit(
            "Predictions do not cover the same test rows and references; "
            "compare systems evaluated on one corpus build and direction"
        )
    if baseline["direction"].nunique() != 1:
        raise SystemExit("Predictions must contain exactly one direction")
    return baseline, system


def delta_label(delta: float, lower: float, upper: float) -> str:
    """Say whether a headline difference is noise, incremental, or large."""
    if lower <= 0.0 <= upper or abs(delta) < NOISE_BELOW:
        return "noise"
    return "large" if abs(delta) > LARGE_ABOVE else "incremental"


def add_delta_labels(report: dict, languages: list[str], headline: str) -> None:
    """Label every scope by its ``headline`` metric and list the slices too small to trust."""
    report["headline_metric"] = headline
    scopes = [report["metrics"], report["macro"], *report["by_stratum"].values()]
    for key in ("macro_by_source_corpus", "long_sentences"):
        scope = report.get(key)
        if scope and headline in scope:
            scopes.append(scope)
    for values in scopes:
        metric = values[headline]
        metric["label"] = delta_label(metric["delta"], metric["delta_lower"], metric["delta_upper"])
    segments = Counter(languages)
    report["segments_by_stratum"] = dict(sorted(segments.items()))
    report["small_slices"] = sorted(name for name, count in segments.items() if count < MIN_SEGMENTS)


def format_report(report: dict) -> str:
    headline = report["headline_metric"]

    def row(label: str, values: dict) -> str:
        cells = []
        for name in METRIC_NAMES:
            metric = values[name]
            marker = "*" if metric["p_value"] < 0.05 else ""
            cells.append(
                f"{metric['delta']:+.2f} [{metric['delta_lower']:+.2f}, {metric['delta_upper']:+.2f}] "
                f"p={metric['p_value']:.3f}{marker}"
            )
        cells.append(values[headline]["label"])
        return f"| {label} | " + " | ".join(cells) + " |"

    lines = [
        "| Scope | " + " | ".join(f"{name} delta [95% CI]" for name in METRIC_NAMES)
        + f" | {headline} change |",
        "|---|" + "---|" * (len(METRIC_NAMES) + 1),
        row("All test rows", report["metrics"]),
        row("Macro average over languages", report["macro"]),
    ]
    source_macro = report.get("macro_by_source_corpus")
    if source_macro and headline in source_macro:
        lines.append(row(f"Macro average over source corpora ({source_macro['groups']} groups)", source_macro))
    long_sentences = report.get("long_sentences")
    if long_sentences and headline in long_sentences:
        label = f"Long sentences ({long_sentences['length_bin']}, n={long_sentences['segments']})"
        lines.append(row(label, long_sentences))
    lines.extend(row(f"`{language}`", values) for language, values in report["by_stratum"].items())
    return "\n".join(lines)


def source_macro_comparison(
    baseline_statistics: SentenceStatistics,
    system_statistics: SentenceStatistics,
    sources: list[str],
    *,
    samples: int,
    seed: int,
) -> dict[str, object]:
    """Pair the systems with each source corpus weighted equally."""
    groups = [name for name, count in Counter(sources).items() if count >= MIN_SOURCE_SEGMENTS]
    if not groups:
        return {"status": "skipped", "groups": 0, "min_segments": MIN_SOURCE_SEGMENTS}
    comparison = paired_bootstrap_comparison(
        baseline_statistics,
        system_statistics,
        strata=sources,
        samples=samples,
        seed=seed,
        min_stratum_size=MIN_SOURCE_SEGMENTS,
    )
    return {
        "status": "complete",
        "groups": len(groups),
        "min_segments": MIN_SOURCE_SEGMENTS,
        **comparison["macro"],
    }


def long_sentence_comparison(
    baseline_statistics: SentenceStatistics,
    system_statistics: SentenceStatistics,
    baseline: pd.DataFrame,
    *,
    samples: int,
    seed: int,
) -> dict[str, object]:
    """Pair the systems on the top source-length bin alone."""
    rows = [index for index, value in enumerate(baseline["length_bin"].tolist()) if value == TOP_LENGTH_BIN]
    if not rows:
        return {"status": "empty", "length_bin": TOP_LENGTH_BIN, "segments": 0}
    languages = [baseline["lang_code"].tolist()[index] for index in rows]
    comparison = paired_bootstrap_comparison(
        baseline_statistics.subset(rows),
        system_statistics.subset(rows),
        strata=languages,
        samples=samples,
        seed=seed,
    )
    return {
        "status": "complete",
        "length_bin": TOP_LENGTH_BIN,
        "segments": len(rows),
        **comparison["metrics"],
    }


def compare_systems(
    baseline: pd.DataFrame,
    system: pd.DataFrame,
    *,
    lowercase: bool,
    samples: int,
    seed: int,
) -> dict[str, object]:
    """Return paired deltas for every scope of the comparison report."""
    direction = str(baseline["direction"].iloc[0])
    references = baseline["ref"].tolist()
    scoring = {"lowercase": lowercase, "bleu_tokenize": bleu_tokenizer_for(direction)}
    baseline_statistics = sentence_statistics(baseline["hyp_default"].tolist(), references, **scoring)
    system_statistics = sentence_statistics(system["hyp_default"].tolist(), references, **scoring)
    languages = baseline["lang_code"].tolist()
    report: dict[str, object] = {
        "schema_version": 2,
        "complete": True,
        "direction": direction,
        "stratification": "language",
        **paired_bootstrap_comparison(
            baseline_statistics,
            system_statistics,
            strata=languages,
            samples=samples,
            seed=seed,
        ),
    }
    report["macro_by_source_corpus"] = source_macro_comparison(
        baseline_statistics,
        system_statistics,
        baseline["source_corpus"].tolist(),
        samples=samples,
        seed=seed,
    )
    report["long_sentences"] = long_sentence_comparison(
        baseline_statistics,
        system_statistics,
        baseline,
        samples=samples,
        seed=seed,
    )
    add_delta_labels(report, languages, headline_metric(direction))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lowercase-bleu", action="store_true")
    args = parser.parse_args()
    if args.samples <= 0:
        raise SystemExit("--samples must be positive")
    return args


def main() -> None:
    args = parse_args()
    baseline, system = paired_predictions(args.baseline, args.system)
    report = {
        "baseline": str(args.baseline),
        "system": str(args.system),
        **compare_systems(
            baseline,
            system,
            lowercase=args.lowercase_bleu,
            samples=args.samples,
            seed=args.seed,
        ),
    }
    print(f"Delta is system minus baseline over {report['sentences']:,} sentences. Lower TER is better.")
    print(format_report(report))
    print("* p < 0.05, paired bootstrap")
    if report["small_slices"]:
        slices = ", ".join(f"{name} ({report['segments_by_stratum'][name]})" for name in report["small_slices"])
        print(f"Warning: fewer than {MIN_SEGMENTS} segments, so treat these results with caution: {slices}")
    if args.output_json:
        write_json(args.output_json, report)
        print(f"comparison: {args.output_json}")


if __name__ == "__main__":
    main()
