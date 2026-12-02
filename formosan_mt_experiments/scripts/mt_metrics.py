#!/usr/bin/env python3
"""Corpus MT metrics built on per-sentence sufficient statistics.

chrF++, BLEU, chrF2, and TER are corpus-level functions of per-sentence counts.
Extracting those counts once lets every slice, bootstrap resample, and paired
system comparison sum rows instead of scoring the text again.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from formosan_mt_inference import restore_chinese_punctuation
from sacrebleu.metrics import BLEU, CHRF, TER

# Reports list metrics in this order. headline_metric picks the headline.
METRIC_NAMES = ("chrF++", "BLEU", "chrF2", "TER")
CONFIDENCE = 0.95
# Bounds one block of bootstrap resample counts to about 32 MB.
RESAMPLE_BLOCK_CELLS = 4_000_000
# A source corpus needs this many test segments to weigh equally in the
# source-balanced macro average.
MIN_SOURCE_SEGMENTS = 30
# The top source-length bin assigned by length_bin.
TOP_LENGTH_BIN = "033_plus"


def length_bin(tokens: int) -> str:
    if tokens <= 3:
        return "001_003"
    if tokens <= 8:
        return "004_008"
    if tokens <= 16:
        return "009_016"
    if tokens <= 32:
        return "017_032"
    return TOP_LENGTH_BIN


def is_chinese_output(direction: str) -> bool:
    return str(direction).strip().lower() == "f2zh"


def bleu_tokenizer_for(direction: str) -> str:
    """Chinese output has no word boundaries, so it needs sacreBLEU's zh tokenizer."""
    return "zh" if is_chinese_output(direction) else "13a"


def headline_metric(direction: str) -> str:
    """Name the headline metric for a direction.

    chrF++ adds word n-grams, and an unspaced Chinese sentence is about one
    word, so Chinese output uses chrF2, which reads character n-grams only.
    """
    return "chrF2" if is_chinese_output(direction) else "chrF++"


def finalize_hypotheses(hypotheses: Sequence[str], direction: str) -> list[str]:
    """Restore Chinese punctuation in Chinese output; leave other targets alone.

    Every system scored into Chinese passes through this before saving and scoring.
    """
    if not is_chinese_output(direction):
        return list(hypotheses)
    return [restore_chinese_punctuation(str(text)) for text in hypotheses]


def mbr_select(candidates: Sequence[str]) -> str:
    """Pick the candidate with the highest mean chrF2 against the other candidates.

    Ties go to the earliest candidate, which is the best-scoring beam.
    """
    if len(candidates) < 2:
        return str(candidates[0])
    chrf = CHRF()
    utilities = [
        sum(chrf.sentence_score(str(candidate), [str(other)]).score for j, other in enumerate(candidates) if j != i)
        for i, candidate in enumerate(candidates)
    ]
    return str(candidates[int(np.argmax(utilities))])


@dataclass(frozen=True)
class SentenceStatistics:
    """Sufficient statistics and diagnostics for one hypothesis set.

    ``counts`` holds one row per sentence with the chrF++, BLEU, and TER count
    columns side by side. chrF2 reads the character n-gram columns of chrF++.
    Summing rows gives the counts of any subcorpus.
    """

    counts: np.ndarray
    exact: np.ndarray
    empty: np.ndarray
    hypothesis_characters: np.ndarray
    reference_characters: np.ndarray
    source_copy: np.ndarray | None
    _metrics: dict[str, object]
    _columns: dict[str, slice]

    def __len__(self) -> int:
        return len(self.counts)

    @property
    def signatures(self) -> dict[str, str]:
        return {name: str(metric.get_signature()) for name, metric in self._metrics.items()}

    def subset(self, rows: np.ndarray | Sequence[int]) -> SentenceStatistics:
        """Return statistics over selected sentences, reusing the same metric setup."""
        if not len(rows):
            raise ValueError("Cannot subset to zero sentences.")
        return SentenceStatistics(
            counts=self.counts[rows],
            exact=self.exact[rows],
            empty=self.empty[rows],
            hypothesis_characters=self.hypothesis_characters[rows],
            reference_characters=self.reference_characters[rows],
            source_copy=None if self.source_copy is None else self.source_copy[rows],
            _metrics=self._metrics,
            _columns=self._columns,
        )

    def scores_from_totals(self, totals: np.ndarray) -> dict[str, float]:
        """Score one row of summed counts."""
        return {
            name: float(metric._compute_score_from_stats(totals[self._columns[name]]).score)
            for name, metric in self._metrics.items()
        }

    def score(self, rows: np.ndarray | None = None) -> dict[str, object]:
        """Return metrics and degeneration diagnostics for all rows or a subset."""

        def select(values: np.ndarray) -> np.ndarray:
            return values if rows is None else values[rows]

        counts = select(self.counts)
        if not len(counts):
            raise ValueError("Cannot score an empty corpus.")
        metrics: dict[str, object] = dict(self.scores_from_totals(counts.sum(axis=0)))
        metrics["exact_match_rate"] = float(select(self.exact).mean())
        metrics["empty_output_rate"] = float(select(self.empty).mean())
        metrics["character_length_ratio"] = float(
            select(self.hypothesis_characters).sum() / max(int(select(self.reference_characters).sum()), 1)
        )
        metrics["signatures"] = self.signatures
        if self.source_copy is not None:
            metrics["source_copy_rate"] = float(select(self.source_copy).mean())
        return metrics


def sentence_statistics(
    hypotheses: Sequence[str],
    references: Sequence[str],
    *,
    sources: Sequence[str] | None = None,
    lowercase: bool = False,
    bleu_tokenize: str = "13a",
) -> SentenceStatistics:
    """Tokenize and count every sentence pair exactly once."""
    if len(hypotheses) != len(references):
        raise ValueError("Hypothesis/reference counts do not match.")
    if sources is not None and len(sources) != len(hypotheses):
        raise ValueError("Source/hypothesis counts do not match.")
    if not len(hypotheses):
        raise ValueError("Cannot score an empty corpus.")

    hyps = [str(text).strip() for text in hypotheses]
    refs = [str(text).strip() for text in references]
    metrics = {
        "chrF++": CHRF(word_order=2),
        "BLEU": BLEU(tokenize=bleu_tokenize, effective_order=True, lowercase=lowercase),
        "chrF2": CHRF(),
        "TER": TER(
            normalized=True,
            asian_support=bleu_tokenize == "zh",
            case_sensitive=not lowercase,
        ),
    }
    blocks: list[np.ndarray] = []
    columns: dict[str, slice] = {}
    offset = 0
    for name, metric in metrics.items():
        if name == "chrF2":
            continue
        block = np.asarray(metric._extract_corpus_statistics(hyps, [refs]), dtype=np.float64)
        blocks.append(block)
        columns[name] = slice(offset, offset + block.shape[1])
        offset += block.shape[1]
    # chrF++ stores (hyp, ref, match) counts for each character order first and
    # each word order after, so its leading columns are exactly chrF2's counts.
    chrf_start = columns["chrF++"].start
    columns["chrF2"] = slice(chrf_start, chrf_start + 3 * metrics["chrF2"].order)
    # sacreBLEU sets this while extracting, and the signature needs it.
    metrics["chrF2"].num_refs = metrics["chrF++"].num_refs
    source_copy = None
    if sources is not None:
        source_copy = np.array(
            [
                " ".join(hyp.casefold().split()) == " ".join(str(source).casefold().split())
                for hyp, source in zip(hyps, sources, strict=True)
            ],
            dtype=bool,
        )
    return SentenceStatistics(
        counts=np.hstack(blocks),
        exact=np.array([hyp == ref for hyp, ref in zip(hyps, refs, strict=True)], dtype=bool),
        empty=np.array([not hyp for hyp in hyps], dtype=bool),
        hypothesis_characters=np.array([len(text) for text in hyps], dtype=np.int64),
        reference_characters=np.array([len(text) for text in refs], dtype=np.int64),
        source_copy=source_copy,
        _metrics=metrics,
        _columns=columns,
    )


def score_translations(
    hypotheses: Sequence[str],
    references: Sequence[str],
    *,
    sources: Sequence[str] | None = None,
    lowercase: bool = False,
    bleu_tokenize: str = "13a",
) -> dict[str, object]:
    """Return comparable corpus MT metrics plus basic degeneration diagnostics."""
    return sentence_statistics(
        hypotheses,
        references,
        sources=sources,
        lowercase=lowercase,
        bleu_tokenize=bleu_tokenize,
    ).score()


def stratum_rows(strata: Sequence[str] | None, size: int) -> dict[str, np.ndarray]:
    """Map each stratum name to its row positions, in sorted name order."""
    if strata is None:
        return {"all": np.arange(size)}
    if len(strata) != size:
        raise ValueError("Strata count does not match the scored sentences")
    names = np.asarray([str(name) for name in strata], dtype=object)
    return {name: np.flatnonzero(names == name) for name in sorted(set(names.tolist()))}


# Scores are kept per view: the pooled corpus, the unweighted stratum average,
# and each stratum. Internally a view is keyed by ``(report key, stratum)``.
View = tuple[str, str]
POOLED: View = ("metrics", "")
MACRO: View = ("macro", "")


def _with_macro(
    by_stratum: dict[str, dict],
    pooled: dict,
    macro_strata: Sequence[str] | None = None,
) -> dict[View, dict]:
    names = list(by_stratum) if macro_strata is None else list(macro_strata)
    if not names:
        raise ValueError("Macro average needs at least one stratum.")
    return {
        POOLED: pooled,
        MACRO: {name: np.mean([by_stratum[stratum][name] for stratum in names], axis=0) for name in METRIC_NAMES},
        **{("by_stratum", stratum): scores for stratum, scores in by_stratum.items()},
    }


def _report(views: dict[View, object]) -> dict[str, object]:
    return {
        "metrics": views[POOLED],
        "macro": views[MACRO],
        "by_stratum": {stratum: value for (key, stratum), value in views.items() if key == "by_stratum"},
    }


def _observed_scores(
    statistics: SentenceStatistics,
    groups: dict[str, np.ndarray],
    macro_strata: Sequence[str] | None = None,
) -> dict[View, dict]:
    return _with_macro(
        {name: statistics.scores_from_totals(statistics.counts[rows].sum(axis=0)) for name, rows in groups.items()},
        statistics.scores_from_totals(statistics.counts.sum(axis=0)),
        macro_strata,
    )


def eligible_strata(groups: dict[str, np.ndarray], min_stratum_size: int) -> list[str]:
    """Return the strata large enough to weigh equally in a macro average."""
    return [name for name, rows in groups.items() if len(rows) >= min_stratum_size]


def macro_average(
    statistics: SentenceStatistics,
    strata: Sequence[str],
    *,
    min_stratum_size: int = 0,
) -> dict[str, object]:
    """Average each metric over strata so large groups do not dominate."""
    groups = stratum_rows(strata, len(statistics))
    eligible = eligible_strata(groups, min_stratum_size)
    if not eligible:
        raise ValueError("No stratum reaches the minimum size.")
    macro = _observed_scores(statistics, {name: groups[name] for name in eligible})[MACRO]
    return {"groups": len(eligible), **{name: float(macro[name]) for name in METRIC_NAMES}}


def _resampled_totals(
    counts: np.ndarray,
    groups: dict[str, np.ndarray],
    samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Return ``(samples, width)`` summed counts per stratum.

    Drawing a stratum of ``m`` rows with replacement is a multinomial count
    over its rows, so each block of resamples is one matrix product.
    """
    rng = np.random.default_rng(seed)
    totals: dict[str, np.ndarray] = {}
    for name, rows in groups.items():
        block = counts[rows]
        size = len(rows)
        probabilities = np.full(size, 1.0 / size)
        output = np.empty((samples, counts.shape[1]), dtype=np.float64)
        step = max(1, RESAMPLE_BLOCK_CELLS // size)
        for start in range(0, samples, step):
            draws = rng.multinomial(size, probabilities, size=min(step, samples - start))
            output[start : start + len(draws)] = draws.astype(np.float64) @ block
        totals[name] = output
    return totals


def _resampled_scores(
    statistics: SentenceStatistics,
    totals: dict[str, np.ndarray],
    macro_strata: Sequence[str] | None = None,
) -> dict[View, dict]:
    def scored(values: np.ndarray) -> dict[str, np.ndarray]:
        rows = [statistics.scores_from_totals(row) for row in values]
        return {name: np.array([row[name] for row in rows]) for name in METRIC_NAMES}

    return _with_macro(
        {name: scored(values) for name, values in totals.items()},
        scored(sum(totals.values())),
        macro_strata,
    )


def _interval(values: np.ndarray) -> dict[str, float]:
    tail = (1.0 - CONFIDENCE) / 2 * 100
    lower, median, upper = np.percentile(values, [tail, 50.0, 100.0 - tail])
    return {"lower": float(lower), "median": float(median), "upper": float(upper)}


def bootstrap_confidence_intervals(
    statistics: SentenceStatistics,
    *,
    strata: Sequence[str] | None = None,
    samples: int = 1000,
    seed: int = 42,
    min_stratum_size: int = 0,
) -> dict[str, object]:
    """Return deterministic stratified bootstrap intervals.

    ``metrics`` covers the pooled corpus, ``macro`` the unweighted stratum
    average, and ``by_stratum`` each stratum on its own. ``min_stratum_size``
    keeps smaller strata in the resampling but out of the macro average.
    """
    if samples <= 0:
        raise ValueError("Bootstrap samples must be positive")
    groups = stratum_rows(strata, len(statistics))
    macro_strata = eligible_strata(groups, min_stratum_size)
    if not macro_strata:
        raise ValueError("No stratum reaches the minimum size.")
    resampled = _resampled_scores(
        statistics,
        _resampled_totals(statistics.counts, groups, samples, seed),
        macro_strata,
    )
    return {
        "samples": samples,
        "seed": seed,
        "confidence": CONFIDENCE,
        **_report(
            {view: {name: _interval(scores[name]) for name in METRIC_NAMES} for view, scores in resampled.items()}
        ),
    }


def paired_bootstrap_comparison(
    baseline: SentenceStatistics,
    system: SentenceStatistics,
    *,
    strata: Sequence[str] | None = None,
    samples: int = 1000,
    seed: int = 42,
    min_stratum_size: int = 0,
) -> dict[str, object]:
    """Test whether two systems differ on the same test sentences.

    Both systems are scored on identical stratified resamples. ``delta`` is
    system minus baseline; lower TER is better. The two-sided p-value is the
    shifted paired bootstrap test: the share of resampled differences, centered
    on their mean, that are at least as large as the observed difference.
    ``min_stratum_size`` keeps smaller strata in the resampling but out of the
    macro average.
    """
    if samples <= 0:
        raise ValueError("Bootstrap samples must be positive")
    if len(baseline) != len(system):
        raise ValueError("Paired comparison needs the same sentences for both systems")
    if baseline.signatures != system.signatures:
        raise ValueError("Paired comparison needs identical metric configurations")
    groups = stratum_rows(strata, len(baseline))
    macro_strata = eligible_strata(groups, min_stratum_size)
    if not macro_strata:
        raise ValueError("No stratum reaches the minimum size.")
    width = baseline.counts.shape[1]
    totals = _resampled_totals(np.hstack([baseline.counts, system.counts]), groups, samples, seed)
    baseline_resampled = _resampled_scores(
        baseline,
        {name: values[:, :width] for name, values in totals.items()},
        macro_strata,
    )
    system_resampled = _resampled_scores(
        system,
        {name: values[:, width:] for name, values in totals.items()},
        macro_strata,
    )
    baseline_observed = _observed_scores(baseline, groups, macro_strata)
    system_observed = _observed_scores(system, groups, macro_strata)

    def compared(view: View) -> dict[str, dict[str, float]]:
        output = {}
        for name in METRIC_NAMES:
            delta = float(system_observed[view][name] - baseline_observed[view][name])
            differences = system_resampled[view][name] - baseline_resampled[view][name]
            interval = _interval(differences)
            centered = np.abs(differences - differences.mean())
            output[name] = {
                "baseline": float(baseline_observed[view][name]),
                "system": float(system_observed[view][name]),
                "delta": delta,
                "delta_lower": interval["lower"],
                "delta_upper": interval["upper"],
                "p_value": float((np.sum(centered >= abs(delta)) + 1) / (samples + 1)) if delta else 1.0,
            }
        return output

    return {
        "samples": samples,
        "seed": seed,
        "confidence": CONFIDENCE,
        "sentences": len(baseline),
        **_report({view: compared(view) for view in system_observed}),
    }


def macro_report(
    statistics: SentenceStatistics,
    strata: Sequence[str],
    *,
    min_stratum_size: int = 0,
    samples: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Return an unweighted stratum average with its bootstrap interval.

    Strata below ``min_stratum_size`` do not enter the average.
    """
    groups = stratum_rows(strata, len(statistics))
    if not eligible_strata(groups, min_stratum_size):
        return {
            "status": "skipped",
            "groups": 0,
            "min_segments": min_stratum_size,
            "reason": "no stratum reaches the minimum size",
        }
    section: dict[str, object] = {
        "status": "complete",
        "min_segments": min_stratum_size,
        **macro_average(statistics, strata, min_stratum_size=min_stratum_size),
    }
    if samples > 0:
        intervals = bootstrap_confidence_intervals(
            statistics,
            strata=strata,
            samples=samples,
            seed=seed,
            min_stratum_size=min_stratum_size,
        )
        section["bootstrap_95_ci"] = {
            "status": "complete",
            "samples": samples,
            "seed": seed,
            "confidence": CONFIDENCE,
            "metrics": intervals["macro"],
        }
    else:
        section["bootstrap_95_ci"] = {"status": "skipped", "samples": 0, "seed": seed}
    return section


def long_sentence_report(
    statistics: SentenceStatistics,
    length_bins: Sequence[str],
    languages: Sequence[str],
    *,
    samples: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Summarize the top source-length bin with a stratified bootstrap interval."""
    if len(length_bins) != len(statistics) or len(languages) != len(statistics):
        raise ValueError("Length bins and languages must match the scored sentences")
    bins = np.asarray([str(value) for value in length_bins], dtype=object)
    rows = np.flatnonzero(bins == TOP_LENGTH_BIN)
    section: dict[str, object] = {"length_bin": TOP_LENGTH_BIN, "segments": int(len(rows))}
    if not len(rows):
        section["status"] = "empty"
        section["bootstrap_95_ci"] = {"status": "skipped", "samples": 0, "seed": seed}
        return section
    selected = statistics.subset(rows)
    section["status"] = "complete"
    section.update(selected.score())
    if samples > 0:
        strata = np.asarray([str(value) for value in languages], dtype=object)[rows]
        intervals = bootstrap_confidence_intervals(
            selected,
            strata=strata.tolist(),
            samples=samples,
            seed=seed,
        )
        section["bootstrap_95_ci"] = {
            "status": "complete",
            "samples": samples,
            "seed": seed,
            "confidence": CONFIDENCE,
            "metrics": intervals["metrics"],
        }
    else:
        section["bootstrap_95_ci"] = {"status": "skipped", "samples": 0, "seed": seed}
    return section
