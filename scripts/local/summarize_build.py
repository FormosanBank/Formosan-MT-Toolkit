#!/usr/bin/env python3
"""Print size tables for a completed corpus build, optionally against another.

The numbers come from the build's own manifests, so the tables are instant and
always describe exactly what the release gates checked.

    python scripts/local/summarize_build.py corpus_builds/public_no_bible
    python scripts/local/summarize_build.py corpus_builds/public_no_bible \\
        --compare /backups/public_no_bible_august --sources
    python scripts/local/summarize_build.py corpus_builds/private_no_bible \\
        --overlap-with corpus_builds/public_no_bible

``--overlap-with`` is the exception: it reads the final corpus rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from corpus_quality import exact_key

TARGETS = (("English", "en"), ("Chinese", "zh"))
LANGUAGE_COLUMNS = (
    ("Human pairs", "human_rows"),
    ("Synthetic", "synthetic_rows"),
    ("Lexical", "lexical_rows"),
    ("Eval-eligible", "eligible_human_sentence_rows"),
    ("Train", "train_rows"),
    ("Validate", "validate_rows"),
    ("Test", "test_rows"),
)
SOURCE_COLUMNS = (
    ("Human pairs", "human_input_rows"),
    ("Synthetic", "synthetic_input_rows"),
    ("Eval-eligible", "eligible_human_rows"),
    ("Validate", "validate_rows"),
    ("Test", "test_rows"),
)


def load_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read {path}: {exc}") from exc
    if payload.get("complete") is not True:
        raise SystemExit(f"Build artifact is incomplete: {path}")
    return payload


def load_optional_json(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if payload.get("complete") is True else None


def load_build(root: Path) -> dict:
    """Read the build manifest and both hard-split reports."""
    manifest = load_json(root / "mt_build_manifest.json")
    final_dir = Path(
        manifest.get("outputs", {}).get("final_corpus_dir")
        or root / "pivot_corpora_final"
    )
    return {
        "root": root,
        "manifest": manifest,
        "monolingual": load_optional_json(final_dir / "monolingual_export.json"),
        "reports": {
            short: load_json(
                root / "formosan_mt_experiments" / "data" / f"splits_{short}_v1" / "report_in_domain_hard.json"
            )
            for _, short in TARGETS
        },
    }


def language_rows(report: dict) -> dict[str, dict[str, int]]:
    return {
        language: {key: int(values.get(key, 0)) for _, key in LANGUAGE_COLUMNS}
        for language, values in sorted(report["languages"].items())
    }


def monolingual_rows(report: dict) -> dict[str, dict[str, int]]:
    return {
        str(code): {
            "initial_rows": int(values.get("initial_rows", 0)),
            "output_rows": int(values.get("output_rows", 0)),
            "duplicate_rows": int(values.get("duplicate_rows", 0)),
            "eval_overlap_rows": int(values.get("eval_overlap_rows", 0)),
        }
        for code, values in sorted(report.get("languages", {}).items())
    }


def source_rows(report: dict) -> dict[str, dict[str, int]]:
    """Sum each source corpus over all languages."""
    totals: dict[str, dict[str, int]] = {}
    for sources in report["source_strata"].values():
        for source, values in sources.items():
            row = totals.setdefault(source, {key: 0 for _, key in SOURCE_COLUMNS})
            for _, key in SOURCE_COLUMNS:
                row[key] += int(values.get(key, 0))
    return dict(sorted(totals.items(), key=lambda item: (-item[1]["human_input_rows"], item[0])))


def cell(value: int, previous: int | None) -> str:
    if previous is None or previous == value:
        return f"{value:,}"
    return f"{value:,} ({value - previous:+,})"


def table(
    label: str,
    columns: tuple[tuple[str, str], ...],
    rows: dict[str, dict[str, int]],
    previous: dict[str, dict[str, int]] | None,
) -> str:
    """Render a Markdown table with a total row and optional signed changes."""
    keys = [key for _, key in columns]
    empty = {key: 0 for key in keys}
    names = list(rows)
    if previous is not None:
        names += [name for name in previous if name not in rows]

    def line(name: str, current: dict[str, int], old: dict[str, int] | None) -> str:
        cells = [cell(current[key], None if old is None else old[key]) for key in keys]
        return f"| {name} | " + " | ".join(cells) + " |"

    def total(values: dict[str, dict[str, int]]) -> dict[str, int]:
        return {key: sum(row[key] for row in values.values()) for key in keys}

    lines = [
        f"| {label} | " + " | ".join(title for title, _ in columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for name in names:
        old = None if previous is None else previous.get(name, empty)
        lines.append(line(f"`{name}`", rows.get(name, empty), old))
    lines.append(line("**Total**", total(rows), None if previous is None else total(previous)))
    return "\n".join(lines)


def describe(build: dict, label: str) -> str:
    manifest = build["manifest"]
    settings = manifest["settings"]
    return (
        f"`{label}`: built {manifest['created_at'][:10]} at toolkit commit "
        f"`{manifest['repository'].get('commit', 'unknown')[:7]}`, QC `{settings['qc_revision'][:7]}`, "
        f"{'public' if settings['public'] else 'all visible'} sources, "
        f"{'with' if settings['with_pivot'] else 'without'} DeepL pivot"
    )


def build_labels(build: dict, baseline: dict | None) -> tuple[str, str]:
    """Name builds by directory, adding the parent when both share a name."""
    roots = [build["root"]] + ([] if baseline is None else [baseline["root"]])
    if len({root.name for root in roots}) < len(roots):
        labels = [f"{root.parent.name}/{root.name}" for root in roots]
    else:
        labels = [root.name for root in roots]
    return labels[0], labels[-1]


def summarize(build: dict, baseline: dict | None, *, sources: bool) -> str:
    label, baseline_label = build_labels(build, baseline)
    sections = [describe(build, label)]
    if baseline is not None:
        sections.append(f"Changes in parentheses are against {describe(baseline, baseline_label)}")
    for title, short in TARGETS:
        report = build["reports"][short]
        old_report = None if baseline is None else baseline["reports"][short]
        sections.append(
            f"## {title}\n\n"
            + table(
                "Language",
                LANGUAGE_COLUMNS,
                language_rows(report),
                None if old_report is None else language_rows(old_report),
            )
        )
        if sources:
            sections.append(
                table(
                    "Source corpus",
                    SOURCE_COLUMNS,
                    source_rows(report),
                    None if old_report is None else source_rows(old_report),
                )
            )
    if build.get("monolingual"):
        columns = (
            ("Input sentences", "initial_rows"),
            ("Exported", "output_rows"),
            ("Duplicates", "duplicate_rows"),
            ("Removed as val/test overlap", "eval_overlap_rows"),
        )
        current = monolingual_rows(build["monolingual"])
        previous = (
            monolingual_rows(baseline["monolingual"])
            if baseline is not None and baseline.get("monolingual")
            else None
        )
        sections.append(
            "## Monolingual Formosan sentences\n\n"
            + table("Language", columns, current, previous)
        )
    return "\n\n".join(sections)


def human_pairs(root: Path, title: str, short: str) -> dict[str, set[tuple[str, str]]]:
    """Read one build's final human pairs by language, keyed like deduplication."""
    path = root / "pivot_corpora_final" / f"big_corpus_{short}_in_domain_hard.csv"
    target_column = f"{title.lower()}_sentence"
    columns = ["lang_code", "formosan_sentence", target_column, "pivot_origin"]
    try:
        header = pd.read_csv(path, nrows=0).columns
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read final corpus {path}: {exc}") from exc
    if "variant_of" in header:
        columns.append("variant_of")
    try:
        frame = pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read final corpus {path}: {exc}") from exc
    frame = frame[frame["pivot_origin"].eq("original")]
    if "variant_of" in frame:
        frame = frame[frame["variant_of"].astype(str).str.strip().eq("")]
    pairs: dict[str, set[tuple[str, str]]] = {}
    for language, source, target in zip(
        frame["lang_code"], frame["formosan_sentence"], frame[target_column], strict=True
    ):
        pairs.setdefault(language, set()).add((exact_key(source), exact_key(target)))
    return pairs


def overlap_table(
    current: dict[str, set[tuple[str, str]]],
    other: dict[str, set[tuple[str, str]]],
) -> str:
    """Show how many of the other build's pairs this build also has."""

    def line(name: str, found: int, total: int) -> str:
        share = f"{found / total:.1%}" if total else "n/a"
        return f"| {name} | {total:,} | {found:,} | {share} |"

    lines = ["| Language | Other build's pairs | Found here | Share |", "|---|---:|---:|---:|"]
    counts = {language: (len(pairs & current.get(language, set())), len(pairs)) for language, pairs in other.items()}
    lines += [line(f"`{language}`", *counts[language]) for language in sorted(counts)]
    lines.append(
        line("**Total**", sum(found for found, _ in counts.values()), sum(total for _, total in counts.values()))
    )
    return "\n".join(lines)


def summarize_overlap(build: dict, other: dict) -> str:
    label, other_label = build_labels(build, other)
    sections = [f"Human pairs of `{other_label}` found in `{label}`"]
    for title, short in TARGETS:
        sections.append(
            f"## {title} overlap\n\n"
            + overlap_table(
                human_pairs(build["root"], title, short),
                human_pairs(other["root"], title, short),
            )
        )
    return "\n\n".join(sections)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build_root", type=Path)
    parser.add_argument("--compare", type=Path, help="Earlier build root to show changes against.")
    parser.add_argument(
        "--overlap-with",
        type=Path,
        help="Also report how many of this build's human pairs appear in build_root.",
    )
    parser.add_argument("--sources", action="store_true", help="Also list every source corpus.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build = load_build(args.build_root.expanduser().resolve())
    baseline = load_build(args.compare.expanduser().resolve()) if args.compare else None
    print(summarize(build, baseline, sources=args.sources))
    if args.overlap_with:
        print()
        print(summarize_overlap(build, load_build(args.overlap_with.expanduser().resolve())))


if __name__ == "__main__":
    main()
