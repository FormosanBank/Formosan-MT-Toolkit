#!/usr/bin/env python3
"""Nearest-training-source translation memory baseline.

For every evaluation source sentence, return the target of the most similar
training pair in the same Formosan language. Similarity is Jaccard over
NFKC-casefolded character 3/4/5-grams, the feature orders used by split leakage
checks. An inverted index over training n-grams avoids all-pairs comparison, and
near-ubiquitous n-grams are skipped so one query scans a bounded number of
postings. Similarity is then exact Jaccard over the retained n-grams.

The predictions CSV has the columns ``compare_predictions.py`` needs, so the
memory baseline can be compared with a trained system on the same test rows.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from mt_common import (
    bool_series,
    direction_choices,
    is_formosan_to_target,
    normalize_target_language,
    normalize_text,
    read_parallel_csv,
    source_corpus,
    target_col_for,
    target_language_from_direction,
    target_units,
    write_json,
)
from mt_metrics import (
    bleu_tokenizer_for,
    finalize_hypotheses,
    headline_metric,
    length_bin,
    macro_average,
    sentence_statistics,
)
from split_similarity import character_ngrams

# A gram is indexed only when it occurs in at most this share of a language's
# training rows. Function-word fragments otherwise dominate a query scan
# without identifying near-duplicates. Short corpora index every gram.
MAX_GRAM_DOCUMENT_SHARE = 0.05
MIN_GRAM_DOCUMENT_LIMIT = 50


@dataclass(frozen=True)
class MemoryMatch:
    """The training pair selected for one evaluation sentence."""

    row_id: str
    target: str
    similarity: float


class LanguageMemoryIndex:
    """Inverted character n-gram index over one language's training pairs."""

    def __init__(
        self,
        sources: list[str],
        targets: list[str],
        row_ids: list[str],
    ) -> None:
        texts = [normalize_text(source) for source in sources]
        frequencies: Counter[str] = Counter()
        for text in texts:
            frequencies.update(character_ngrams(text))
        limit = max(
            MIN_GRAM_DOCUMENT_LIMIT,
            int(len(texts) * MAX_GRAM_DOCUMENT_SHARE),
        )
        self.targets = [str(target) for target in targets]
        self.row_ids = [str(row_id) for row_id in row_ids]
        self.sizes = [0] * len(texts)
        self.pruned = {gram for gram, count in frequencies.items() if count > limit}
        self.postings: dict[str, list[int]] = {}
        for row, text in enumerate(texts):
            kept = [gram for gram in character_ngrams(text) if frequencies[gram] <= limit]
            self.sizes[row] = len(kept)
            for gram in kept:
                self.postings.setdefault(gram, []).append(row)

    def best(self, source: str) -> MemoryMatch | None:
        """Return the most similar training pair, or None without an indexed shared gram."""
        query_grams = character_ngrams(normalize_text(source))
        indexed = [gram for gram in query_grams if gram in self.postings]
        if not indexed:
            return None
        counts: Counter[int] = Counter()
        for gram in indexed:
            counts.update(self.postings[gram])
        # Pruned grams are excluded from training sizes too, so the union uses
        # the same feature set on both sides. Absent grams still count because
        # no training row can match them.
        query_size = len(query_grams) - sum(1 for gram in query_grams if gram in self.pruned)
        best_row = -1
        best_intersection = 0
        best_denominator = 1
        for row, intersection in counts.items():
            denominator = query_size + self.sizes[row] - intersection
            # Integer comparison avoids rounding. Grams come from a set, so rows
            # arrive in any order; ties go to the earliest training row.
            gain = intersection * best_denominator - best_intersection * denominator
            if best_row < 0 or gain > 0 or (gain == 0 and row < best_row):
                best_row = row
                best_intersection = intersection
                best_denominator = denominator
        if best_row < 0:
            return None
        return MemoryMatch(
            row_id=self.row_ids[best_row],
            target=self.targets[best_row],
            similarity=best_intersection / best_denominator,
        )


def build_memory_indexes(
    train: pd.DataFrame,
    *,
    source_col: str,
    target_col: str,
) -> dict[str, LanguageMemoryIndex]:
    """Index training pairs separately for every Formosan language."""
    indexes: dict[str, LanguageMemoryIndex] = {}
    for language, group in train.groupby("lang_code", sort=True):
        indexes[str(language)] = LanguageMemoryIndex(
            group[source_col].astype(str).tolist(),
            group[target_col].astype(str).tolist(),
            group["row_id"].astype(str).tolist(),
        )
    return indexes


def memory_predictions(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    direction: str,
    source_col: str,
    target_col: str,
) -> pd.DataFrame:
    """Retrieve one training target per evaluation row.

    ``target_col`` is the English or Chinese column. The retrieved target is
    that column for Formosan-to-target directions and ``formosan_sentence``
    for target-to-Formosan directions.
    """
    memory_target_col = target_col if is_formosan_to_target(direction) else "formosan_sentence"
    indexes = build_memory_indexes(train, source_col=source_col, target_col=memory_target_col)
    missing = sorted(set(evaluation["lang_code"].astype(str)) - set(indexes))
    if missing:
        raise SystemExit(
            "Memory baseline has evaluation rows but no training rows for: " + ", ".join(missing)
        )
    hypotheses: list[str] = []
    matched_row_ids: list[str] = []
    similarities: list[float] = []
    for source, language in zip(
        evaluation[source_col].astype(str),
        evaluation["lang_code"].astype(str),
        strict=True,
    ):
        match = indexes[language].best(source)
        if match is None:
            hypotheses.append("")
            matched_row_ids.append("")
            similarities.append(0.0)
        else:
            hypotheses.append(match.target)
            matched_row_ids.append(match.row_id)
            similarities.append(match.similarity)
    hypotheses = finalize_hypotheses(hypotheses, direction)
    if is_formosan_to_target(direction):
        source = evaluation["formosan_sentence"]
        reference = evaluation[target_col]
        source_language = "formosan"
    else:
        source = evaluation[target_col]
        reference = evaluation["formosan_sentence"]
        source_language = target_language_from_direction(direction)
    source_corpora = (
        evaluation["source_corpus"].astype(str)
        if "source_corpus" in evaluation
        else evaluation["source"].map(source_corpus)
    )
    return pd.DataFrame(
        {
            "row_id": evaluation["row_id"].astype(str),
            "lang_code": evaluation["lang_code"].astype(str),
            "direction": direction,
            "eval_tier": evaluation["eval_tier"] if "eval_tier" in evaluation else "",
            "source_corpus": source_corpora,
            "source": evaluation["source"].astype(str),
            "dialect": evaluation["dialect"].astype(str),
            "pivot_origin": evaluation["pivot_origin"].astype(str),
            "src": source.astype(str),
            "ref": reference.astype(str),
            "length_bin": [length_bin(target_units(text, source_language)) for text in source],
            "hyp": hypotheses,
            "hyp_default": hypotheses,
            "memory_match_row_id": matched_row_ids,
            "memory_similarity": similarities,
        },
        index=evaluation.index,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--target-lang", choices=["english", "chinese"], required=True)
    parser.add_argument("--target-col")
    parser.add_argument("--direction", choices=direction_choices(), required=True)
    parser.add_argument("--split", default="test", choices=["test", "validate"])
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_lang = normalize_target_language(args.target_lang, args.target_col)
    target_col = args.target_col or target_col_for(target_lang)
    if target_language_from_direction(args.direction, target_lang) != target_lang:
        raise SystemExit(f"Direction {args.direction} does not target {target_lang}")
    full = read_parallel_csv(
        args.input,
        target_col=target_col,
        columns=["split", "row_id", "row_type", "pivot_origin", "eval_tier", "source_corpus"],
    )
    if "source_corpus" not in full:
        full["source_corpus"] = full["source"].map(source_corpus)
    train = full[full["split"].astype(str).str.lower().eq("train")].copy()
    evaluation = full[full["split"].astype(str).str.lower().eq(args.split)].copy()
    if train.empty:
        raise SystemExit("Memory baseline requires training rows")
    if evaluation.empty:
        raise SystemExit(f"No rows with split={args.split}")
    if not evaluation["row_type"].astype(str).eq("sentence").all():
        raise SystemExit("Evaluation rows must be sentence pairs")
    if (
        not bool_series(evaluation["mt_eval_eligible"], context="evaluation rows:mt_eval_eligible").all()
        or evaluation["mt_normalization_confidence"].astype(str).eq("ambiguous").any()
    ):
        raise SystemExit("Evaluation contains MT-ineligible or ambiguous-normalization rows")
    source_col = "formosan_sentence" if is_formosan_to_target(args.direction) else target_col
    predictions = memory_predictions(
        train,
        evaluation,
        direction=args.direction,
        source_col=source_col,
        target_col=target_col,
    ).sort_values("row_id", kind="stable").reset_index(drop=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_csv, index=False)
    print(f"predictions: {args.output_csv}")

    bleu_tokenize = bleu_tokenizer_for(args.direction)
    statistics = sentence_statistics(
        predictions["hyp_default"].tolist(),
        predictions["ref"].tolist(),
        sources=predictions["src"].tolist(),
        bleu_tokenize=bleu_tokenize,
    )
    positions = predictions.groupby("lang_code", sort=True).indices
    report = {
        "schema_version": 1,
        "complete": True,
        "baseline": "nearest-training-source",
        "input": str(args.input),
        "direction": args.direction,
        "target_lang": target_lang,
        "split": args.split,
        "samples": len(predictions),
        "bleu_tokenize": bleu_tokenize,
        "headline_metric": headline_metric(args.direction),
        "global": {"samples": len(predictions), **statistics.score()},
        "macro_by_language": macro_average(statistics, predictions["lang_code"].tolist()),
        "by_language": {
            str(language): {"samples": len(rows), **statistics.score(rows)}
            for language, rows in positions.items()
        },
    }
    print(json.dumps({"global": report["global"], "macro_by_language": report["macro_by_language"]}, indent=2))
    if args.output_json:
        write_json(args.output_json, report)
        print(f"metrics: {args.output_json}")


if __name__ == "__main__":
    main()
