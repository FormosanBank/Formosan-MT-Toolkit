from __future__ import annotations

import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
from compare_predictions import main as compare_main
from compare_predictions import paired_predictions
from memory_baseline import LanguageMemoryIndex, memory_predictions
from memory_baseline import main as memory_main
from mt_common import normalize_text
from split_similarity import character_ngrams
from support import mt_contract_fields


def jaccard(left: str, right: str) -> float:
    left_grams = character_ngrams(normalize_text(left))
    right_grams = character_ngrams(normalize_text(right))
    union = left_grams | right_grams
    return len(left_grams & right_grams) / len(union) if union else 0.0


def fixture_rows() -> list[dict]:
    train = [
        ("tr-ami-1", "ami", "kapla miron tasu", "the red boat is here", "紅色的船在這裡"),
        ("tr-ami-2", "ami", "noma kiro vali", "the wind is strong today", "今天風很大"),
        ("tr-ami-3", "ami", "sapal tua lina", "she walks to the river", "她走到河邊"),
        ("tr-ami-4", "ami", "dama toro sepi nala", "we are working here", "我們在這裡工作"),
        ("tr-bnn-1", "bnn", "bulan kasi repo", "the moon is bright", "月亮很亮"),
        ("tr-bnn-2", "bnn", "dama toro sepi", "they are working in the field", "他們在田裡工作"),
    ]
    evaluation = [
        ("te-ami-1", "ami", "kapla miron tasu ona", "the red boat is here again", "紅色的船又在這裡"),
        ("te-ami-2", "ami", "dama toro sepi", "we are working here", "我們在這裡工作"),
        ("te-ami-3", "ami", "zuma lika toro", "a different sentence", "一個不同的句子"),
        ("te-bnn-1", "bnn", "bulan kasi repo", "the moon is bright", "月亮很亮"),
    ]
    rows: list[dict] = []
    for split, entries in (("train", train), ("test", evaluation)):
        for row_id, language, formosan, english, chinese in entries:
            rows.append(
                {
                    "row_id": row_id,
                    "lang_code": language,
                    "formosan_sentence": formosan,
                    "english_sentence": english,
                    "chinese_sentence": chinese,
                    "source": "FormosanBank/Corpora/Fixture/XML/sample.xml",
                    "dialect": "default",
                    "row_type": "sentence",
                    "pivot_origin": "original",
                    "split": split,
                    "eval_tier": "",
                    "source_corpus": "Fixture",
                    **mt_contract_fields(formosan),
                }
            )
    return rows


def fixture_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(fixture_rows())
    return (
        frame[frame["split"].eq("train")].reset_index(drop=True),
        frame[frame["split"].eq("test")].reset_index(drop=True),
    )


class LanguageMemoryIndexTests(unittest.TestCase):
    def test_returns_the_nearest_training_pair(self) -> None:
        index = LanguageMemoryIndex(
            ["kapla miron tasu", "noma kiro vali", "sapal tua lina"],
            ["the red boat is here", "the wind is strong today", "she walks to the river"],
            ["tr-1", "tr-2", "tr-3"],
        )
        match = index.best("kapla miron tasu ona")
        self.assertIsNotNone(match)
        self.assertEqual(match.row_id, "tr-1")
        self.assertEqual(match.target, "the red boat is here")
        self.assertGreater(match.similarity, 0.5)

    def test_ties_go_to_the_earliest_training_row(self) -> None:
        words = [letter * 4 for letter in "abcdefghijklmnopqrst"]
        index = LanguageMemoryIndex(words, words, [f"row-{word[0]}" for word in words])
        match = index.best(" ".join(reversed(words)))
        self.assertEqual(match.row_id, "row-a")

    def test_no_shared_gram_produces_no_match(self) -> None:
        index = LanguageMemoryIndex(["kapla miron tasu"], ["the red boat is here"], ["tr-1"])
        self.assertIsNone(index.best("zzz qqq"))

    def test_nearest_neighbor_matches_all_pairs_search(self) -> None:
        rng = random.Random(917)
        alphabet = "abcdefghij klmno"
        sources = [
            "".join(rng.choice(alphabet) for _ in range(rng.randint(5, 40)))
            for _ in range(40)
        ]
        targets = [f"target {position}" for position in range(len(sources))]
        row_ids = [f"tr-{position}" for position in range(len(sources))]
        index = LanguageMemoryIndex(sources, targets, row_ids)
        queries = sources[:15] + [
            "".join(rng.choice(alphabet) for _ in range(rng.randint(2, 30)))
            for _ in range(10)
        ]
        for query in queries:
            best_similarity = max(jaccard(query, source) for source in sources)
            match = index.best(query)
            if best_similarity == 0.0:
                self.assertIsNone(match)
                continue
            self.assertIsNotNone(match)
            position = int(match.row_id.removeprefix("tr-"))
            self.assertAlmostEqual(match.similarity, best_similarity)
            self.assertEqual(match.similarity, jaccard(query, sources[position]))

    def test_ubiquitous_grams_are_skipped_but_distinctive_grams_match(self) -> None:
        with (
            mock.patch("memory_baseline.MIN_GRAM_DOCUMENT_LIMIT", 1),
            mock.patch("memory_baseline.MAX_GRAM_DOCUMENT_SHARE", 0.0),
        ):
            index = LanguageMemoryIndex(
                ["common phrase alpha", "common phrase beta", "common phrase gamma"],
                ["first", "second", "third"],
                ["tr-1", "tr-2", "tr-3"],
            )
        self.assertIsNone(index.best("common phrase"))
        match = index.best("common phrase alpha")
        self.assertIsNotNone(match)
        self.assertEqual(match.target, "first")


class MemoryPredictionTests(unittest.TestCase):
    def test_matches_are_restricted_to_the_same_language(self) -> None:
        train, evaluation = fixture_frames()
        predictions = memory_predictions(
            train,
            evaluation,
            direction="f2en",
            source_col="formosan_sentence",
            target_col="english_sentence",
        )
        row = predictions.loc[predictions["row_id"].eq("te-ami-2")].iloc[0]
        self.assertEqual(row["memory_match_row_id"], "tr-ami-4")
        self.assertEqual(row["hyp_default"], "we are working here")
        self.assertEqual(row["ref"], "we are working here")

    def test_target_to_formosan_retrieves_the_formosan_training_target(self) -> None:
        train, evaluation = fixture_frames()
        predictions = memory_predictions(
            train,
            evaluation,
            direction="en2f",
            source_col="english_sentence",
            target_col="english_sentence",
        )
        row = predictions.loc[predictions["row_id"].eq("te-ami-1")].iloc[0]
        self.assertEqual(row["src"], "the red boat is here again")
        self.assertEqual(row["ref"], "kapla miron tasu ona")
        self.assertEqual(row["hyp_default"], "kapla miron tasu")

    def test_retrieved_chinese_is_restored_like_model_output(self) -> None:
        train, evaluation = fixture_frames()
        train.loc[train["row_id"].eq("tr-ami-4"), "chinese_sentence"] = "我們在這裡,工作?"
        for direction, expected in (("f2zh", "我們在這裡，工作？"), ("f2en", "we are working here")):
            predictions = memory_predictions(
                train,
                evaluation,
                direction=direction,
                source_col="formosan_sentence",
                target_col="chinese_sentence" if direction == "f2zh" else "english_sentence",
            )
            row = predictions.loc[predictions["row_id"].eq("te-ami-2")].iloc[0]
            self.assertEqual(row["hyp_default"], expected)


class MemoryBaselineCliTests(unittest.TestCase):
    def run_baseline(
        self,
        corpus: Path,
        output: Path,
        report: Path,
        *,
        direction: str,
        target_lang: str,
    ) -> dict:
        with mock.patch.object(
            sys,
            "argv",
            [
                "memory_baseline.py",
                "--input",
                str(corpus),
                "--target-lang",
                target_lang,
                "--direction",
                direction,
                "--output-csv",
                str(output),
                "--output-json",
                str(report),
            ],
        ), contextlib.redirect_stdout(io.StringIO()):
            memory_main()
        return json.loads(report.read_text(encoding="utf-8"))

    def test_cli_writes_comparable_predictions_for_both_orientations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus = root / "big_corpus_en_in_domain_hard.csv"
            pd.DataFrame(fixture_rows()).to_csv(corpus, index=False)
            expected = pd.DataFrame(fixture_rows()).set_index("row_id")
            train_ids = {
                row["row_id"] for row in fixture_rows() if row["split"] == "train"
            }
            for direction, source_column, reference_column, expected_hypothesis in (
                ("f2en", "formosan_sentence", "english_sentence", "the red boat is here"),
                ("en2f", "english_sentence", "formosan_sentence", "kapla miron tasu"),
            ):
                output = root / f"predictions_{direction}.csv"
                metrics = self.run_baseline(
                    corpus,
                    output,
                    root / f"metrics_{direction}.json",
                    direction=direction,
                    target_lang="english",
                )
                predictions = pd.read_csv(output, keep_default_na=False)
                self.assertEqual(len(predictions), 4)
                self.assertEqual(set(predictions["direction"]), {direction})
                self.assertTrue(set(predictions["memory_match_row_id"]).issubset(train_ids))
                for row in predictions.itertuples(index=False):
                    self.assertEqual(row.src, expected.at[row.row_id, source_column])
                    self.assertEqual(row.ref, expected.at[row.row_id, reference_column])
                first = predictions.loc[predictions["row_id"].eq("te-ami-1")].iloc[0]
                self.assertEqual(first["hyp_default"], expected_hypothesis)
                self.assertEqual(
                    predictions.loc[predictions["row_id"].eq("te-ami-2"), "memory_match_row_id"].iloc[0],
                    "tr-ami-4",
                )
                self.assertTrue(metrics["complete"])
                self.assertEqual(metrics["samples"], 4)
                self.assertEqual(set(metrics["by_language"]), {"ami", "bnn"})
                self.assertIn("chrF++", metrics["global"])
                self.assertIn("chrF++", metrics["by_language"]["ami"])
                baseline, system = paired_predictions(output, output)
                self.assertEqual(len(baseline), len(system))

    def test_compare_predictions_accepts_the_memory_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus = root / "big_corpus_en_in_domain_hard.csv"
            pd.DataFrame(fixture_rows()).to_csv(corpus, index=False)
            output = root / "predictions.csv"
            self.run_baseline(
                corpus,
                output,
                root / "metrics.json",
                direction="f2en",
                target_lang="english",
            )
            comparison = root / "comparison.json"
            with mock.patch.object(
                sys,
                "argv",
                [
                    "compare_predictions.py",
                    "--baseline",
                    str(output),
                    "--system",
                    str(output),
                    "--samples",
                    "50",
                    "--output-json",
                    str(comparison),
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                compare_main()
            result = json.loads(comparison.read_text(encoding="utf-8"))
            self.assertTrue(result["complete"])
            self.assertEqual(result["direction"], "f2en")
            self.assertEqual(result["metrics"]["chrF++"]["delta"], 0.0)
            predictions = pd.read_csv(output, dtype=str, keep_default_na=False).set_index("row_id")
            self.assertEqual(predictions.loc["te-ami-1", "length_bin"], "004_008")
            self.assertEqual(predictions.loc["te-ami-2", "length_bin"], "001_003")


if __name__ == "__main__":
    unittest.main()
