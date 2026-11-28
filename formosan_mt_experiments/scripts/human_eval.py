#!/usr/bin/env python3
"""Build and score a blind side-by-side human evaluation kit.

``export`` samples the same test segments from two prediction files, stratified
by source corpus and length bin, randomizes the system order per row, and
writes an annotator CSV plus a separate answer key. ``score`` reads a completed
sheet, unblinds it, and reports per-language preference rates with a two-sided
sign test and a Wilson interval.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import pandas as pd
from mt_common import write_json

SCHEMA_VERSION = 1
DEFAULT_SEGMENTS_PER_LANGUAGE = 120
DEFAULT_SEED = 42
Z_95 = 1.959963984540054
PREDICTION_COLUMNS = [
    "row_id",
    "lang_code",
    "direction",
    "source_corpus",
    "length_bin",
    "src",
    "ref",
    "hyp_default",
]
SHARED_COLUMNS = ["row_id", "lang_code", "direction", "source_corpus", "length_bin", "src", "ref"]
SHEET_COLUMNS = [
    "segment_id",
    "direction",
    "lang_code",
    "source",
    "reference",
    "output_a",
    "output_b",
    "preference",
    "error_notes",
]
KEY_COLUMNS = [
    "segment_id",
    "direction",
    "lang_code",
    "source_corpus",
    "length_bin",
    "row_id",
    "a_role",
    "b_role",
]
PREFERENCE_VALUES = {"a": "A", "b": "B", "tie": "T"}


def read_predictions(path: Path) -> pd.DataFrame:
    """Load one prediction file with the columns the kit needs."""
    try:
        frame = pd.read_csv(path, usecols=PREDICTION_COLUMNS, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read predictions {path}: {exc}") from exc
    if frame.empty:
        raise SystemExit(f"Predictions are empty: {path}")
    if frame["row_id"].duplicated().any():
        raise SystemExit(f"Predictions need unique row_id values: {path}")
    # Empty provenance cells would otherwise form their own strata.
    frame["source_corpus"] = frame["source_corpus"].replace("", "unknown")
    frame["length_bin"] = frame["length_bin"].replace("", "unknown")
    return frame.sort_values("row_id", kind="stable").reset_index(drop=True)


def load_pair(baseline_path: Path, system_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both systems and refuse anything but one shared test set."""
    baseline = read_predictions(baseline_path)
    system = read_predictions(system_path)
    if len(baseline) != len(system) or not baseline[SHARED_COLUMNS].equals(system[SHARED_COLUMNS]):
        raise SystemExit(
            "Predictions do not cover the same test rows, sources, and references; "
            "export one kit from two systems evaluated on one corpus build and direction"
        )
    if baseline["direction"].nunique() != 1:
        raise SystemExit("Predictions must contain exactly one direction")
    return baseline, system


def allocate_strata(sizes: dict[tuple[str, str], int], total: int) -> dict[tuple[str, str], int]:
    """Split a sample size over strata in proportion to their sizes.

    Uses the largest-remainder method so the allocation sums to ``total`` and
    every stratum stays within its own size.
    """
    available = sum(sizes.values())
    if total >= available:
        return dict(sizes)
    if total <= 0:
        return {}
    floors: dict[tuple[str, str], int] = {}
    remainders: dict[tuple[str, str], int] = {}
    for key in sorted(sizes):
        numerator = sizes[key] * total
        floors[key] = numerator // available
        remainders[key] = numerator % available
    leftover = total - sum(floors.values())
    ranked = sorted(sizes, key=lambda key: (-remainders[key], key))
    for key in ranked[:leftover]:
        floors[key] += 1
    return floors


def select_segments(
    baseline: pd.DataFrame,
    system: pd.DataFrame,
    *,
    per_language: int,
    seed: int,
) -> pd.DataFrame:
    """Sample cells of direction by language, then stratify by source and length.

    Each selected row records which system was shown in position A.
    """
    merged = baseline[[*SHARED_COLUMNS, "hyp_default"]].rename(columns={"hyp_default": "baseline_hyp"})
    merged = merged.merge(
        system[["row_id", "hyp_default"]].rename(columns={"hyp_default": "system_hyp"}),
        on="row_id",
        validate="one_to_one",
    )
    rng = random.Random(seed)
    selections: list[pd.DataFrame] = []
    for _, cell in merged.groupby(["direction", "lang_code"], sort=True):
        target = min(per_language, len(cell))
        strata = {
            (str(source), str(length)): stratum.sort_values("row_id", kind="stable")
            for (source, length), stratum in cell.groupby(["source_corpus", "length_bin"], sort=True)
        }
        allocation = allocate_strata({key: len(stratum) for key, stratum in strata.items()}, target)
        for key in sorted(strata):
            count = allocation.get(key, 0)
            if count:
                positions = rng.sample(range(len(strata[key])), count)
                selections.append(strata[key].iloc[positions])
    if not selections:
        return pd.DataFrame(columns=[*SHARED_COLUMNS, "baseline_hyp", "system_hyp"])
    selected = pd.concat(selections, ignore_index=True)
    selected = selected.sort_values(["direction", "lang_code", "row_id"], kind="stable").reset_index(drop=True)
    role_rng = random.Random(seed + 1)
    selected["a_role"] = [role_rng.choice(("baseline", "system")) for _ in range(len(selected))]
    selected["b_role"] = selected["a_role"].map({"baseline": "system", "system": "baseline"})
    selected["segment_id"] = [f"seg-{index:05d}" for index in range(1, len(selected) + 1)]
    return selected


def build_sheets(selected: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the annotator sheet and the answer key for a selection."""
    sheet = pd.DataFrame(
        {
            "segment_id": selected["segment_id"],
            "direction": selected["direction"],
            "lang_code": selected["lang_code"],
            "source": selected["src"],
            "reference": selected["ref"],
            "output_a": selected["system_hyp"].where(selected["a_role"].eq("system"), selected["baseline_hyp"]),
            "output_b": selected["system_hyp"].where(selected["a_role"].eq("baseline"), selected["baseline_hyp"]),
            "preference": "",
            "error_notes": "",
        },
        columns=SHEET_COLUMNS,
    )
    key = selected[KEY_COLUMNS].copy()
    return sheet, key


def run_export(args: argparse.Namespace) -> None:
    if args.segments_per_language <= 0:
        raise SystemExit("--segments-per-language must be positive")
    output: Path = args.output_dir
    if any((output / name).exists() for name in ("segments.csv", "answer_key.csv")):
        raise SystemExit(f"A kit already exists in {output}; choose another --output-dir to keep its judgments")
    baseline, system = load_pair(args.baseline, args.system)
    selected = select_segments(
        baseline,
        system,
        per_language=args.segments_per_language,
        seed=args.seed,
    )
    if selected.empty:
        raise SystemExit("No segments selected from the prediction files")
    sheet, key = build_sheets(selected)
    output.mkdir(parents=True, exist_ok=True)
    # Excel needs the byte order mark to read Chinese text as UTF-8.
    sheet.to_csv(output / "segments.csv", index=False, encoding="utf-8-sig")
    key.to_csv(output / "answer_key.csv", index=False)
    by_language = selected["lang_code"].value_counts().sort_index().to_dict()
    write_json(
        output / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "direction": str(baseline["direction"].iloc[0]),
            "baseline": str(args.baseline),
            "system": str(args.system),
            "seed": args.seed,
            "segments_per_language": args.segments_per_language,
            "segments": len(sheet),
            "sampled_by_language": {str(language): int(count) for language, count in by_language.items()},
            "a_role_counts": {
                role: int(count)
                for role, count in selected["a_role"].value_counts().sort_index().items()
            },
        },
    )
    print(f"segments: {output / 'segments.csv'}")
    print(f"answer key: {output / 'answer_key.csv'}")
    summary = ", ".join(f"{language} {count}" for language, count in by_language.items())
    print(f"{len(sheet):,} segments: {summary}")


def read_table(path: Path, required: list[str], label: str) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read {label} {path}: {exc}") from exc
    if frame.empty:
        raise SystemExit(f"{label} is empty: {path}")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise SystemExit(f"{label} is missing columns: {', '.join(missing)}")
    if frame["segment_id"].duplicated().any():
        raise SystemExit(f"{label} has duplicate segment_id values: {path}")
    return frame


def load_judgments(segments_path: Path, key_path: Path) -> pd.DataFrame:
    """Join a completed sheet to the key and normalize preference values."""
    sheet = read_table(segments_path, ["segment_id", "preference"], "completed sheet")
    key = read_table(key_path, ["segment_id", "lang_code", "a_role", "b_role"], "answer key")
    sheet_ids = set(sheet["segment_id"])
    key_ids = set(key["segment_id"])
    if sheet_ids != key_ids:
        raise SystemExit(
            "Completed sheet and answer key cover different segments: "
            f"{len(key_ids - sheet_ids)} missing and {len(sheet_ids - key_ids)} unexpected"
        )
    if not key["a_role"].isin({"baseline", "system"}).all() or not key["b_role"].isin({"baseline", "system"}).all():
        raise SystemExit("Answer key roles must be baseline or system")
    if (key["a_role"] == key["b_role"]).any():
        raise SystemExit("Answer key must place different systems in positions A and B")
    judgments = sheet[["segment_id", "preference"]].merge(key, on="segment_id", validate="one_to_one", sort=False)
    normalized = judgments["preference"].str.strip().str.casefold()
    invalid = ~normalized.isin({"", *PREFERENCE_VALUES})
    if invalid.any():
        examples = ", ".join(judgments.loc[invalid, "segment_id"].head(10))
        raise SystemExit(f"Preference must be A, B, tie, or blank; invalid segments: {examples}")
    judgments["preference"] = normalized.map(lambda value: PREFERENCE_VALUES.get(value, ""))
    return judgments


def tally(judgments: pd.DataFrame) -> dict[str, int]:
    counts = {"baseline_wins": 0, "system_wins": 0, "ties": 0, "unjudged": 0}
    for preference, a_role, b_role in zip(
        judgments["preference"], judgments["a_role"], judgments["b_role"], strict=True
    ):
        if not preference:
            counts["unjudged"] += 1
        elif preference == "T":
            counts["ties"] += 1
        else:
            winner = a_role if preference == "A" else b_role
            counts[f"{winner}_wins"] += 1
    return counts


def sign_test_pvalue(wins: int, losses: int) -> float | None:
    """Two-sided exact binomial test of wins against losses, ties removed."""
    total = wins + losses
    if total == 0:
        return None
    tail = min(wins, losses)
    log_half = -total * math.log(2.0)
    probability = math.fsum(
        math.exp(
            math.lgamma(total + 1)
            - math.lgamma(index + 1)
            - math.lgamma(total - index + 1)
            + log_half
        )
        for index in range(tail + 1)
    )
    return min(1.0, 2.0 * probability)


def wilson_interval(successes: int, total: int, z: float = Z_95) -> list[float] | None:
    """95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        return None
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return [max(0.0, center - margin), min(1.0, center + margin)]


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize_counts(counts: dict[str, int]) -> dict[str, object]:
    judged = counts["baseline_wins"] + counts["system_wins"] + counts["ties"]
    decisive = counts["baseline_wins"] + counts["system_wins"]
    return {
        "segments": judged + counts["unjudged"],
        "judged": judged,
        **counts,
        "system_win_rate": rate(counts["system_wins"], decisive),
        "baseline_win_rate": rate(counts["baseline_wins"], decisive),
        "tie_rate": rate(counts["ties"], judged),
        "system_preference_rate": rate(2 * counts["system_wins"] + counts["ties"], 2 * judged),
        "system_win_rate_95_ci": wilson_interval(counts["system_wins"], decisive),
        "sign_test_p": sign_test_pvalue(counts["system_wins"], counts["baseline_wins"]),
    }


def score_judgments(judgments: pd.DataFrame) -> dict[str, object]:
    """Return overall and per-language preference statistics."""
    by_language = {
        str(language): summarize_counts(tally(group))
        for language, group in judgments.groupby("lang_code", sort=True)
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "complete": True,
        "overall": summarize_counts(tally(judgments)),
        "by_language": by_language,
    }


def format_rate(value: float | None, interval: list[float] | None) -> str:
    if value is None:
        return "n/a"
    if interval is None:
        return f"{value:.1%}"
    return f"{value:.1%} [{interval[0]:.1%}, {interval[1]:.1%}]"


def format_report(report: dict) -> str:
    def row(scope: str, stats: dict) -> str:
        p_value = "n/a" if stats["sign_test_p"] is None else f"{stats['sign_test_p']:.4f}"
        return (
            f"| {scope} | {stats['judged']} | {stats['baseline_wins']} | {stats['system_wins']} "
            f"| {stats['ties']} | {format_rate(stats['system_win_rate'], stats['system_win_rate_95_ci'])} "
            f"| {p_value} |"
        )

    lines = [
        "| Scope | Judged | Baseline wins | System wins | Ties | System win rate (95% CI) | Sign test p |",
        "|---|---:|---:|---:|---:|---|---:|",
        row("All languages", report["overall"]),
        *(row(f"`{language}`", stats) for language, stats in report["by_language"].items()),
    ]
    return "\n".join(lines)


def run_score(args: argparse.Namespace) -> None:
    judgments = load_judgments(args.segments, args.key)
    report = score_judgments(judgments)
    print("Preferences are counted for the system against the baseline; ties are excluded from the sign test.")
    print(format_report(report))
    if report["overall"]["unjudged"]:
        print(f"Unjudged segments: {report['overall']['unjudged']:,}")
    write_json(args.output_json, report)
    print(f"preferences: {args.output_json}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    export = commands.add_parser("export", help="write a blind annotator sheet and answer key")
    export.add_argument("--baseline", type=Path, required=True)
    export.add_argument("--system", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--segments-per-language", type=int, default=DEFAULT_SEGMENTS_PER_LANGUAGE)
    export.add_argument("--seed", type=int, default=DEFAULT_SEED)

    score = commands.add_parser("score", help="unblind a completed sheet and report preferences")
    score.add_argument("--segments", type=Path, required=True)
    score.add_argument("--key", type=Path, required=True)
    score.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "export":
        run_export(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()
