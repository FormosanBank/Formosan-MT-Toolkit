from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bootstrap_predictions
import numpy as np
import pandas as pd
from compare_predictions import (
    add_delta_labels,
    compare_systems,
    delta_label,
    format_report,
    paired_predictions,
)
from evaluate_directional import group_scores, score_predictions
from formosan_mt_inference import restore_chinese_punctuation
from mt_metrics import (
    METRIC_NAMES,
    bleu_tokenizer_for,
    bootstrap_confidence_intervals,
    finalize_hypotheses,
    headline_metric,
    macro_average,
    paired_bootstrap_comparison,
    score_translations,
    sentence_statistics,
)
from sacrebleu.metrics import BLEU, CHRF, TER

WORDS = "ko a i no to ira kako kiso cingra mafana maolah tayni tayra loma wawa ina mama".split()


def synthetic_corpus(size: int, error_rate: float, seed: int) -> tuple[list[str], list[str], list[str]]:
    """Return hypotheses, references, and languages with a known error rate."""
    rng = random.Random(seed)
    references = [" ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 12))) + "." for _ in range(size)]
    hypotheses = [
        " ".join(word if rng.random() > error_rate else rng.choice(WORDS) for word in reference.split())
        for reference in references
    ]
    languages = [("ami", "tay", "bnn")[index % 3] for index in range(size)]
    return hypotheses, references, languages


def prediction_frame(
    hypotheses: list[str],
    references: list[str],
    *,
    sources: list[str],
    length_bins: list[str],
) -> pd.DataFrame:
    """Build the prediction columns that score_predictions reads."""
    return pd.DataFrame(
        {
            "lang_code": [("ami", "tay", "bnn")[index % 3] for index in range(len(references))],
            "source_corpus": sources,
            "dialect": "Coastal",
            "length_bin": length_bins,
            "src": references,
            "ref": references,
            "hyp_default": hypotheses,
            "hyp_oracle": references,
        },
        index=range(900, 900 + len(references)),
    )


class HeadlineAndPunctuationTests(unittest.TestCase):
    def test_headline_metric_depends_on_the_direction(self) -> None:
        self.assertEqual(headline_metric("f2zh"), "chrF2")
        for direction in ("f2en", "en2f", "zh2f"):
            self.assertEqual(headline_metric(direction), "chrF++")

    def test_punctuation_is_restored_next_to_cjk_text(self) -> None:
        cases = {
            "稻田,猴子?": "稻田，猴子？",
            "他說:「你好」,我(們)去了...!;": "他說：「你好」，我（們）去了…！；",
            "他说, 我們( 好) 你? !": "他说，我們（好）你？！",
            "好,": "好，",
            ",好": "，好",
            "他說\"你好\"了。": "他說＂你好＂了。",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(restore_chinese_punctuation(text), expected)

    def test_digits_latin_text_and_urls_are_left_alone(self) -> None:
        for text in (
            "1,000",
            "3.5 and 10:30",
            "Hello, world! (ok) \"quoted\" fine?",
            "see http://example.com/a?id=1,2 now",
            "價格1,000元",
            "",
        ):
            with self.subTest(text=text):
                self.assertEqual(restore_chinese_punctuation(text), text)

    def test_spaces_next_to_cjk_go_but_latin_spacing_stays(self) -> None:
        self.assertEqual(restore_chinese_punctuation("你好, world"), "你好， world")
        self.assertEqual(restore_chinese_punctuation("ok, 你好"), "ok，你好")
        self.assertEqual(restore_chinese_punctuation("再見 (abc) 好"), "再見（abc）好")

    def test_full_width_text_is_unchanged_and_restoration_is_idempotent(self) -> None:
        self.assertEqual(restore_chinese_punctuation("稻田，猴子？「好」（們）…"), "稻田，猴子？「好」（們）…")
        rng = random.Random(3)
        alphabet = list("好你a1 ,?!:;()\".") + ["...", '"']
        for _ in range(3000):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
            once = restore_chinese_punctuation(text)
            self.assertEqual(restore_chinese_punctuation(once), once, text)

    def test_only_chinese_output_is_restored(self) -> None:
        hypotheses = ["稻田,猴子?"]
        self.assertEqual(finalize_hypotheses(hypotheses, "f2zh"), ["稻田，猴子？"])
        for direction in ("f2en", "en2f", "zh2f"):
            self.assertEqual(finalize_hypotheses(hypotheses, direction), hypotheses)


class SentenceStatisticsTests(unittest.TestCase):
    def test_scores_equal_direct_corpus_scoring(self) -> None:
        hypotheses, references, _ = synthetic_corpus(120, 0.4, seed=1)
        metrics = score_translations(hypotheses, references)
        self.assertAlmostEqual(
            metrics["BLEU"],
            BLEU(tokenize="13a", effective_order=True).corpus_score(hypotheses, [references]).score,
        )
        self.assertAlmostEqual(metrics["chrF2"], CHRF().corpus_score(hypotheses, [references]).score)
        self.assertAlmostEqual(
            metrics["chrF++"],
            CHRF(word_order=2).corpus_score(hypotheses, [references]).score,
            delta=1e-6,
        )
        self.assertNotAlmostEqual(metrics["chrF++"], metrics["chrF2"], places=2)
        self.assertEqual(METRIC_NAMES[0], "chrF++")
        self.assertAlmostEqual(metrics["TER"], TER(normalized=True).corpus_score(hypotheses, [references]).score)

    def test_chinese_scores_use_character_tokenization(self) -> None:
        references = ["我今天去學校上課。", "他們在山上打獵", "這是用來測試的句子"]
        hypotheses = ["我今天去學校。", "他們在山上打獵", "這是測試的句子"]
        metrics = score_translations(hypotheses, references, bleu_tokenize="zh")
        self.assertAlmostEqual(
            metrics["BLEU"],
            BLEU(tokenize="zh", effective_order=True).corpus_score(hypotheses, [references]).score,
        )
        self.assertAlmostEqual(
            metrics["TER"],
            TER(normalized=True, asian_support=True).corpus_score(hypotheses, [references]).score,
        )
        self.assertEqual(bleu_tokenizer_for("f2zh"), "zh")
        self.assertEqual(bleu_tokenizer_for("zh2f"), "13a")

    def test_subset_scores_equal_scoring_the_subset_alone(self) -> None:
        hypotheses, references, languages = synthetic_corpus(150, 0.4, seed=2)
        statistics = sentence_statistics(hypotheses, references)
        rows = np.flatnonzero(np.array(languages) == "tay")
        alone = score_translations([hypotheses[row] for row in rows], [references[row] for row in rows])
        subset = statistics.score(rows)
        for name in METRIC_NAMES:
            self.assertAlmostEqual(subset[name], alone[name])

    def test_diagnostics_are_reported(self) -> None:
        metrics = score_translations(
            ["hello world", "talima", ""],
            ["hello world", "talima", "missing"],
            sources=["different", "  TALIMA  ", "source"],
        )
        self.assertAlmostEqual(metrics["exact_match_rate"], 2 / 3)
        self.assertAlmostEqual(metrics["empty_output_rate"], 1 / 3)
        self.assertAlmostEqual(metrics["source_copy_rate"], 1 / 3)
        self.assertAlmostEqual(metrics["character_length_ratio"], 17 / 24)
        self.assertEqual(set(metrics["signatures"]), set(METRIC_NAMES))

    def test_empty_and_mismatched_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_translations([], [])
        with self.assertRaises(ValueError):
            score_translations(["a"], ["a", "b"])
        with self.assertRaises(ValueError):
            sentence_statistics(["a"], ["a"]).score(np.array([], dtype=int))

    def test_group_scores_use_row_positions_not_index_labels(self) -> None:
        hypotheses, references, languages = synthetic_corpus(30, 0.4, seed=3)
        predictions = pd.DataFrame(
            {"lang_code": languages},
            index=range(1000, 1000 + 7 * len(languages), 7),
        )
        groups = group_scores(predictions, "lang_code", sentence_statistics(hypotheses, references))
        self.assertEqual({name: group["samples"] for name, group in groups.items()}, {"ami": 10, "bnn": 10, "tay": 10})
        alone = score_translations(hypotheses[1::3], references[1::3])
        self.assertAlmostEqual(groups["tay"]["BLEU"], alone["BLEU"])


    def test_evaluation_report_sections_share_one_scoring_pass(self) -> None:
        hypotheses, references, languages = synthetic_corpus(60, 0.4, seed=9)
        predictions = pd.DataFrame(
            {
                "lang_code": languages,
                "source_corpus": ["ePark", "NTU"] * 30,
                "dialect": "Coastal",
                "length_bin": ["004_008", "009_016", "017_032"] * 20,
                "src": references,
                "ref": references,
                "hyp_default": hypotheses,
                "hyp_oracle": references,
            },
            index=range(500, 560),
        )
        report = score_predictions(
            predictions,
            ["default", "oracle"],
            lowercase=False,
            bleu_tokenize="13a",
            bootstrap_samples=50,
            bootstrap_seed=42,
        )
        direct = score_translations(hypotheses, references, sources=references)
        self.assertEqual(report["global"], {"samples": 60, **direct})
        self.assertEqual(report["metadata_modes"]["default"], report["global"])
        self.assertAlmostEqual(report["metadata_modes"]["oracle"]["exact_match_rate"], 1.0)
        self.assertEqual(report["macro_by_language"]["groups"], 3)
        self.assertEqual(set(report["by_dialect"]), {"ami/Coastal", "bnn/Coastal", "tay/Coastal"})
        self.assertEqual(set(report["by_metadata_mode"]), {"oracle"})
        self.assertAlmostEqual(report["by_metadata_mode"]["oracle"]["by_dialect"]["ami/Coastal"]["exact_match_rate"], 1.0)
        self.assertEqual(set(report["by_language"]), {"ami", "bnn", "tay"})
        self.assertEqual(set(report["by_source_corpus"]), {"ePark", "NTU"})
        self.assertEqual(sum(group["samples"] for group in report["by_length_bin"].values()), 60)
        confidence = report["bootstrap_95_ci"]
        self.assertEqual(
            (confidence["status"], confidence["stratification"], confidence["samples"]),
            ("complete", "language", 50),
        )
        self.assertEqual(set(confidence["by_stratum"]), {"ami", "bnn", "tay"})

        skipped = score_predictions(
            predictions,
            ["default"],
            lowercase=False,
            bleu_tokenize="13a",
            bootstrap_samples=0,
            bootstrap_seed=42,
        )
        self.assertEqual(skipped["bootstrap_95_ci"]["status"], "skipped")

    def test_source_balanced_macro_weights_sources_equally(self) -> None:
        large_hypotheses, large_references, _ = synthetic_corpus(80, 0.2, seed=20)
        small_hypotheses, small_references, _ = synthetic_corpus(30, 0.6, seed=21)
        tiny_hypotheses, tiny_references, _ = synthetic_corpus(10, 0.5, seed=22)
        hypotheses = large_hypotheses + small_hypotheses + tiny_hypotheses
        references = large_references + small_references + tiny_references
        predictions = prediction_frame(
            hypotheses,
            references,
            sources=["large"] * 80 + ["small"] * 30 + ["tiny"] * 10,
            length_bins=["017_032"] * len(references),
        )
        report = score_predictions(
            predictions,
            ["default"],
            lowercase=False,
            bleu_tokenize="13a",
            bootstrap_samples=40,
            bootstrap_seed=11,
        )
        section = report["macro_by_source_corpus"]
        self.assertEqual((section["status"], section["groups"], section["min_segments"]), ("complete", 2, 30))
        expected = np.mean(
            [
                score_translations(large_hypotheses, large_references)["chrF++"],
                score_translations(small_hypotheses, small_references)["chrF++"],
            ]
        )
        self.assertAlmostEqual(section["chrF++"], expected)
        self.assertNotAlmostEqual(section["chrF++"], report["global"]["chrF++"], delta=1e-6)
        confidence = section["bootstrap_95_ci"]
        self.assertEqual((confidence["status"], confidence["samples"], confidence["seed"]), ("complete", 40, 11))
        self.assertLessEqual(confidence["metrics"]["chrF++"]["lower"], section["chrF++"])
        self.assertGreaterEqual(confidence["metrics"]["chrF++"]["upper"], section["chrF++"])
        self.assertIn("tiny", report["by_source_corpus"])

    def test_source_balanced_macro_skips_when_every_source_is_small(self) -> None:
        hypotheses, references, _ = synthetic_corpus(30, 0.4, seed=23)
        predictions = prediction_frame(
            hypotheses,
            references,
            sources=["first"] * 10 + ["second"] * 10 + ["third"] * 10,
            length_bins=["004_008"] * 30,
        )
        report = score_predictions(
            predictions,
            ["default"],
            lowercase=False,
            bleu_tokenize="13a",
            bootstrap_samples=20,
            bootstrap_seed=5,
        )
        self.assertEqual(
            report["macro_by_source_corpus"],
            {
                "status": "skipped",
                "groups": 0,
                "min_segments": 30,
                "reason": "no stratum reaches the minimum size",
            },
        )

    def test_long_sentence_summary_matches_top_length_bin(self) -> None:
        hypotheses, references, _ = synthetic_corpus(90, 0.4, seed=24)
        length_bins = ["033_plus"] * 40 + ["017_032"] * 30 + ["004_008"] * 20
        predictions = prediction_frame(
            hypotheses,
            references,
            sources=["ePark"] * 90,
            length_bins=length_bins,
        )
        report = score_predictions(
            predictions,
            ["default"],
            lowercase=False,
            bleu_tokenize="13a",
            bootstrap_samples=40,
            bootstrap_seed=12,
        )
        section = report["long_sentences"]
        self.assertEqual((section["status"], section["length_bin"], section["segments"]), ("complete", "033_plus", 40))
        top = report["by_length_bin"]["033_plus"]
        for name in METRIC_NAMES:
            self.assertAlmostEqual(section[name], top[name])
        self.assertAlmostEqual(section["exact_match_rate"], top["exact_match_rate"])
        self.assertEqual(top["samples"], 40)
        confidence = section["bootstrap_95_ci"]
        self.assertEqual((confidence["status"], confidence["samples"]), ("complete", 40))
        self.assertLessEqual(confidence["metrics"]["chrF++"]["lower"], section["chrF++"])

    def test_long_sentence_summary_reports_an_empty_top_bin(self) -> None:
        hypotheses, references, _ = synthetic_corpus(30, 0.4, seed=25)
        predictions = prediction_frame(
            hypotheses,
            references,
            sources=["ePark"] * 30,
            length_bins=["017_032"] * 15 + ["004_008"] * 15,
        )
        report = score_predictions(
            predictions,
            ["default"],
            lowercase=False,
            bleu_tokenize="13a",
            bootstrap_samples=20,
            bootstrap_seed=6,
        )
        section = report["long_sentences"]
        self.assertEqual((section["status"], section["length_bin"], section["segments"]), ("empty", "033_plus", 0))
        self.assertNotIn("chrF++", section)
        self.assertEqual(section["bootstrap_95_ci"]["status"], "skipped")


class BootstrapTests(unittest.TestCase):
    def test_intervals_are_deterministic_and_contain_the_estimate(self) -> None:
        hypotheses, references, languages = synthetic_corpus(300, 0.4, seed=4)
        statistics = sentence_statistics(hypotheses, references)
        first = bootstrap_confidence_intervals(statistics, strata=languages, samples=200, seed=7)
        self.assertEqual(first, bootstrap_confidence_intervals(statistics, strata=languages, samples=200, seed=7))
        self.assertNotEqual(first, bootstrap_confidence_intervals(statistics, strata=languages, samples=200, seed=8))
        self.assertEqual(list(first["by_stratum"]), ["ami", "bnn", "tay"])
        pooled = statistics.score()
        macro = macro_average(statistics, languages)
        self.assertEqual(macro["groups"], 3)
        for name in METRIC_NAMES:
            for interval, estimate in ((first["metrics"][name], pooled[name]), (first["macro"][name], macro[name])):
                self.assertLess(interval["lower"], estimate)
                self.assertLess(estimate, interval["upper"])
                self.assertLessEqual(interval["lower"], interval["median"])
                self.assertLessEqual(interval["median"], interval["upper"])

    def test_resampling_keeps_every_stratum_at_its_own_size(self) -> None:
        # A stratum with one sentence can only be drawn as itself, so its
        # interval collapses. Unstratified resampling would not guarantee that.
        statistics = sentence_statistics(
            ["one two three four", "a b c d", "e f g h"],
            ["one two three four", "a b x d", "e f g z"],
        )
        intervals = bootstrap_confidence_intervals(statistics, strata=["ami", "bnn", "bnn"], samples=50, seed=1)
        self.assertAlmostEqual(intervals["by_stratum"]["ami"]["BLEU"]["lower"], 100.0)
        self.assertAlmostEqual(intervals["by_stratum"]["ami"]["BLEU"]["upper"], 100.0)
        self.assertLess(intervals["by_stratum"]["bnn"]["BLEU"]["lower"], intervals["by_stratum"]["bnn"]["BLEU"]["upper"])

    def test_paired_comparison_separates_real_gains_from_noise(self) -> None:
        _, references, languages = synthetic_corpus(400, 0.0, seed=5)
        weak, _, _ = synthetic_corpus(400, 0.5, seed=5)
        strong, _, _ = synthetic_corpus(400, 0.2, seed=5)
        baseline = sentence_statistics(weak, references)
        better = paired_bootstrap_comparison(
            baseline,
            sentence_statistics(strong, references),
            strata=languages,
            samples=300,
            seed=3,
        )
        self.assertEqual(better["sentences"], 400)
        for view in (better["metrics"], better["macro"], better["by_stratum"]["tay"]):
            self.assertGreater(view["chrF++"]["delta_lower"], 0)
            self.assertGreater(view["BLEU"]["delta"], 0)
            self.assertGreater(view["BLEU"]["delta_lower"], 0)
            self.assertLess(view["TER"]["delta_upper"], 0)
            self.assertLess(view["BLEU"]["p_value"], 0.01)

        same = paired_bootstrap_comparison(baseline, baseline, strata=languages, samples=50, seed=3)
        self.assertEqual(same["metrics"]["chrF2"]["delta"], 0.0)
        self.assertEqual(same["metrics"]["chrF2"]["p_value"], 1.0)

    def test_paired_comparison_does_not_call_resampling_noise_significant(self) -> None:
        # Two systems with the same error rate differ only by chance. The
        # seeds are fixed, so this checks one ordinary draw, not calibration.
        _, references, languages = synthetic_corpus(400, 0.0, seed=6)
        noise = [random.Random(seed) for seed in (11, 12)]
        first, second = (
            [
                " ".join(word if rng.random() > 0.4 else rng.choice(WORDS) for word in reference.split())
                for reference in references
            ]
            for rng in noise
        )
        report = paired_bootstrap_comparison(
            sentence_statistics(first, references),
            sentence_statistics(second, references),
            strata=languages,
            samples=300,
            seed=3,
        )
        self.assertGreater(report["metrics"]["BLEU"]["p_value"], 0.05)
        self.assertLess(report["metrics"]["BLEU"]["delta_lower"], 0)
        self.assertGreater(report["metrics"]["BLEU"]["delta_upper"], 0)

    def test_paired_comparison_rejects_incomparable_systems(self) -> None:
        hypotheses, references, _ = synthetic_corpus(20, 0.3, seed=7)
        statistics = sentence_statistics(hypotheses, references)
        with self.assertRaises(ValueError):
            paired_bootstrap_comparison(statistics, sentence_statistics(hypotheses[:10], references[:10]))
        with self.assertRaises(ValueError):
            paired_bootstrap_comparison(statistics, sentence_statistics(hypotheses, references, lowercase=True))


class PredictionComparisonTests(unittest.TestCase):
    def write_predictions(
        self,
        directory: Path,
        name: str,
        references: list[str],
        *,
        hypotheses: list[str] | None = None,
        sources: list[str] | None = None,
        length_bins: list[str] | None = None,
        shuffle: bool = False,
        direction: str = "f2en",
    ) -> Path:
        frame = pd.DataFrame(
            {
                "row_id": [f"row-{index}" for index in range(len(references))],
                "lang_code": [("ami", "tay")[index % 2] for index in range(len(references))],
                "direction": direction,
                "ref": references,
                "hyp_default": references if hypotheses is None else hypotheses,
                "source_corpus": ["ePark"] * len(references) if sources is None else sources,
                "length_bin": ["004_008"] * len(references) if length_bins is None else length_bins,
            }
        )
        if shuffle:
            frame = frame.iloc[::-1]
        path = directory / name
        frame.to_csv(path, index=False)
        return path

    def test_predictions_are_aligned_by_row_id(self) -> None:
        references = ["one two", "three four", "five six", "seven eight"]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            baseline, system = paired_predictions(
                self.write_predictions(directory, "a.csv", references),
                self.write_predictions(directory, "b.csv", references, shuffle=True),
            )
        self.assertEqual(baseline["row_id"].tolist(), system["row_id"].tolist())
        self.assertEqual(baseline["ref"].tolist(), system["ref"].tolist())

    def test_different_test_sets_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaises(SystemExit):
                paired_predictions(
                    self.write_predictions(directory, "a.csv", ["one two", "three four"]),
                    self.write_predictions(directory, "b.csv", ["one two", "changed reference"]),
                )

    def test_delta_labels_need_both_significance_and_size(self) -> None:
        self.assertEqual(delta_label(5.0, -0.1, 9.0), "noise")
        self.assertEqual(delta_label(0.9, 0.5, 1.3), "noise")
        self.assertEqual(delta_label(1.0, 0.5, 1.5), "incremental")
        self.assertEqual(delta_label(-2.0, -3.0, -1.0), "incremental")
        self.assertEqual(delta_label(3.0, 2.0, 4.0), "incremental")
        self.assertEqual(delta_label(-3.1, -4.0, -2.0), "large")

    def test_report_marks_significant_differences(self) -> None:
        _, references, languages = synthetic_corpus(200, 0.0, seed=8)
        weak, _, _ = synthetic_corpus(200, 0.5, seed=8)
        report = paired_bootstrap_comparison(
            sentence_statistics(weak, references),
            sentence_statistics(references, references),
            strata=languages,
            samples=100,
            seed=1,
        )
        add_delta_labels(report, languages, "chrF++")
        table = format_report(report)
        self.assertIn("| chrF++ change |", table)
        self.assertTrue(table.splitlines()[2].endswith("| large |"))
        self.assertEqual(report["segments_by_stratum"], {"ami": 67, "bnn": 66, "tay": 67})
        self.assertEqual(report["small_slices"], ["ami", "bnn", "tay"])
        self.assertIn("| All test rows |", table)
        self.assertIn("| Macro average over languages |", table)
        self.assertIn("| `tay` |", table)
        self.assertIn("*", table.splitlines()[2])

    def test_comparison_reports_source_macro_and_long_sentences(self) -> None:
        weak, references, _ = synthetic_corpus(110, 0.5, seed=26)
        strong, _, _ = synthetic_corpus(110, 0.2, seed=26)
        sources = ["large"] * 50 + ["second"] * 50 + ["tiny"] * 10
        length_bins = ["033_plus"] * 40 + ["017_032"] * 40 + ["004_008"] * 30
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            baseline, system = paired_predictions(
                self.write_predictions(
                    directory,
                    "baseline.csv",
                    references,
                    hypotheses=weak,
                    sources=sources,
                    length_bins=length_bins,
                ),
                self.write_predictions(
                    directory,
                    "system.csv",
                    references,
                    hypotheses=strong,
                    sources=sources,
                    length_bins=length_bins,
                ),
            )
        report = compare_systems(baseline, system, lowercase=False, samples=40, seed=6)
        macro = report["macro_by_source_corpus"]
        self.assertEqual((macro["status"], macro["groups"], macro["min_segments"]), ("complete", 2, 30))
        self.assertAlmostEqual(macro["chrF++"]["delta"], macro["chrF++"]["system"] - macro["chrF++"]["baseline"])
        self.assertIn("label", macro["chrF++"])
        long_sentences = report["long_sentences"]
        self.assertEqual((long_sentences["status"], long_sentences["segments"]), ("complete", 40))
        self.assertAlmostEqual(
            long_sentences["chrF++"]["delta"],
            long_sentences["chrF++"]["system"] - long_sentences["chrF++"]["baseline"],
        )
        self.assertIn("label", long_sentences["chrF++"])
        table = format_report(report)
        self.assertIn("| Macro average over source corpora (2 groups) |", table)
        self.assertIn("| Long sentences (033_plus, n=40) |", table)

    def test_comparison_reports_an_empty_long_slice(self) -> None:
        hypotheses, references, _ = synthetic_corpus(40, 0.4, seed=27)
        length_bins = ["017_032"] * 20 + ["004_008"] * 20
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            baseline, system = paired_predictions(
                self.write_predictions(directory, "baseline.csv", references, length_bins=length_bins),
                self.write_predictions(
                    directory,
                    "system.csv",
                    references,
                    hypotheses=hypotheses,
                    length_bins=length_bins,
                ),
            )
        report = compare_systems(baseline, system, lowercase=False, samples=20, seed=7)
        self.assertEqual(
            report["long_sentences"],
            {"status": "empty", "length_bin": "033_plus", "segments": 0},
        )
        self.assertNotIn("Long sentences", format_report(report))

    def test_f2zh_comparison_uses_chrf2_as_the_headline(self) -> None:
        weak, references, _ = synthetic_corpus(110, 0.5, seed=26)
        strong, _, _ = synthetic_corpus(110, 0.2, seed=26)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            baseline, system = paired_predictions(
                self.write_predictions(directory, "b.csv", references, hypotheses=weak, direction="f2zh"),
                self.write_predictions(directory, "s.csv", references, hypotheses=strong, direction="f2zh"),
            )
        report = compare_systems(baseline, system, lowercase=False, samples=40, seed=6)
        self.assertEqual(report["headline_metric"], "chrF2")
        self.assertIn("label", report["metrics"]["chrF2"])
        self.assertNotIn("label", report["metrics"]["chrF++"])
        header = format_report(report).splitlines()[0]
        self.assertTrue(header.endswith("| chrF2 change |"))
        self.assertEqual(
            report["metrics"]["chrF2"]["label"],
            delta_label(
                report["metrics"]["chrF2"]["delta"],
                report["metrics"]["chrF2"]["delta_lower"],
                report["metrics"]["chrF2"]["delta_upper"],
            ),
        )

    def test_other_directions_keep_chrf_plus_plus_as_the_headline(self) -> None:
        hypotheses, references, _ = synthetic_corpus(40, 0.4, seed=27)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            baseline, system = paired_predictions(
                self.write_predictions(directory, "b.csv", references),
                self.write_predictions(directory, "s.csv", references, hypotheses=hypotheses),
            )
        report = compare_systems(baseline, system, lowercase=False, samples=20, seed=7)
        self.assertEqual(report["headline_metric"], "chrF++")
        self.assertIn("label", report["metrics"]["chrF++"])
        self.assertNotIn("label", report["metrics"]["chrF2"])


class BootstrapPredictionsTests(unittest.TestCase):
    def test_report_gains_source_macro_and_long_sentence_intervals(self) -> None:
        hypotheses, references, _ = synthetic_corpus(60, 0.4, seed=28)
        predictions = prediction_frame(
            hypotheses,
            references,
            sources=["ePark"] * 60,
            length_bins=["033_plus"] * 20 + ["017_032"] * 20 + ["004_008"] * 20,
        )
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            predictions_path = directory / "predictions.csv"
            metrics_path = directory / "metrics.json"
            predictions.to_csv(predictions_path, index=False)
            metrics_path.write_text(
                json.dumps({"complete": True, "samples": 60, "lowercase_bleu": False, "bleu_tokenize": "13a"}),
                encoding="utf-8",
            )
            argv = [
                "bootstrap_predictions.py",
                "--predictions",
                str(predictions_path),
                "--metrics",
                str(metrics_path),
                "--samples",
                "10",
                "--seed",
                "3",
            ]
            with mock.patch.object(sys, "argv", argv):
                bootstrap_predictions.main()
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(metrics["bootstrap_95_ci"]["status"], "complete")
        self.assertEqual(metrics["macro_by_source_corpus"]["status"], "complete")
        self.assertEqual(metrics["macro_by_source_corpus"]["groups"], 1)
        self.assertEqual(metrics["long_sentences"]["segments"], 20)
        self.assertEqual(metrics["long_sentences"]["bootstrap_95_ci"]["samples"], 10)

