from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import evaluate_directional
import pandas as pd
import torch
import tune_decoding
from mt_metrics import mbr_select

CONTRACT = {"input_sha256": "i", "run_contract_sha256": "r", "checkpoint_metadata_sha256": "c"}
FIXED = {
    "beam": 5,
    "max_length": 128,
    "max_new_tokens": 64,
    "min_new_tokens": 0,
    "no_repeat_ngram_size": 0,
    "repetition_penalty": 1.0,
}
PROFILE = {"generation_defaults": {"length_penalty": 1.0}}


def decoding_args(**overrides) -> SimpleNamespace:
    values = {
        **FIXED,
        "direction": "f2en",
        "length_penalty": 1.0,
        "mbr_candidates": 1,
        "batch_size": 4,
        "decoding_config": None,
    }
    return SimpleNamespace(**{**values, **overrides})


def tuning_file(directory: str, **overrides) -> Path:
    value = {
        "kind": "decoding_tuning",
        "complete": True,
        "split": "validate",
        "direction": "f2en",
        "contract": CONTRACT,
        "fixed_options": FIXED,
        "chosen": {"length_penalty": 1.2, "mbr_candidates": 4, "score": 30.0},
        **overrides,
    }
    path = Path(directory) / "tuned.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


class MbrTests(unittest.TestCase):
    def test_picks_the_consensus_candidate(self) -> None:
        candidates = ["a cat sleeps", "the dog runs home", "the dog runs home", "the dog ran home"]
        self.assertEqual(mbr_select(candidates), "the dog runs home")

    def test_ties_go_to_the_first_candidate(self) -> None:
        self.assertEqual(mbr_select(["abc", "xyz"]), "abc")
        self.assertEqual(mbr_select(["only"]), "only")

    def test_chinese_candidates_are_finalized_before_selection(self) -> None:
        args = SimpleNamespace(
            validate_tags=False,
            target_lang="chinese",
            target_col="chinese_sentence",
            use_tags=True,
            direction="f2zh",
            mbr_candidates=3,
        )
        evaluation = pd.DataFrame({"lang_code": ["ami"], "formosan_sentence": ["a"], "chinese_sentence": ["x"]})
        runtime = SimpleNamespace(
            task_spec=lambda *a, **k: None,
            validate_task=lambda *a, **k: None,
            format_source=lambda row, text, *a, **k: text,
        )
        candidates = [["稻田,猴子?", "稻田,猴子?", "山上的猴子"]]
        with (
            mock.patch.object(evaluate_directional, "metadata_frame", return_value=(evaluation, {})),
            mock.patch.object(evaluate_directional, "generate", return_value=candidates),
        ):
            hypotheses, _ = evaluate_directional.generate_mode(
                evaluation, None, None, mode="default", device=None, args=args, runtime=runtime
            )
        self.assertEqual(hypotheses.tolist(), ["稻田，猴子？"])


class GenerateTests(unittest.TestCase):
    def run_generate(self, candidates: int) -> tuple[list, dict]:
        calls: dict = {}

        def generate_batch(model, tokenizer, batch, task, **kwargs):
            calls.update(kwargs)
            return [f"{text}-{k}" for text in batch for k in range(kwargs["num_return_sequences"])]

        args = decoding_args(mbr_candidates=candidates, batch_size=2)
        runtime = SimpleNamespace(generate_batch=generate_batch)
        outputs = evaluate_directional.generate(
            None, None, ["a", "bb", "ccc"], task=None, device=torch.device("cpu"), args=args,
            description="t", runtime=runtime,
        )
        return outputs, calls

    def test_default_generation_is_unchanged(self) -> None:
        outputs, calls = self.run_generate(1)
        self.assertEqual(outputs, ["a-0", "bb-0", "ccc-0"])
        self.assertEqual(calls["num_beams"], 5)
        self.assertEqual(calls["num_return_sequences"], 1)

    def test_candidates_are_grouped_per_source_in_input_order(self) -> None:
        outputs, calls = self.run_generate(6)
        self.assertEqual(outputs[0], [f"a-{k}" for k in range(6)])
        self.assertEqual(outputs[2][0], "ccc-0")
        self.assertEqual(calls["num_beams"], 6)


class TuningTests(unittest.TestCase):
    sample = pd.DataFrame(
        {
            "lang_code": ["ami", "ami", "tay"],
            "formosan_sentence": ["a", "b", "c"],
            "english_sentence": ["the dog runs", "a big cat", "red bird"],
            "row_id": ["1", "2", "3"],
        }
    )

    def fake_generate_mode(self, outputs: dict[float, list[str]]):
        def generate_mode(sample, tokenizer, model, *, args, **kwargs):
            return pd.Series(outputs[args.length_penalty], index=sample.index), {}

        return generate_mode

    def test_grid_choice_uses_the_headline_metric(self) -> None:
        good = ["the dog runs", "a big cat", "red bird"]
        bad = ["zzz", "qqq", "xxx"]
        args = decoding_args(
            length_penalties=[0.8, 1.0, 1.2], target_col="english_sentence", mbr_candidates=1
        )
        outputs = {0.8: bad, 1.0: good, 1.2: bad}
        with mock.patch.object(
            evaluate_directional, "generate_mode", self.fake_generate_mode(outputs)
        ):
            results = tune_decoding.tune(self.sample, None, None, None, args, None)
        self.assertEqual([r["length_penalty"] for r in results], [0.8, 1.0, 1.2])
        self.assertEqual(tune_decoding.choose(results)["length_penalty"], 1.0)
        self.assertTrue(all("seconds_per_sentence" in r for r in results))
        with mock.patch.object(tune_decoding, "headline_metric", return_value="chrF2") as metric:
            with mock.patch.object(
                evaluate_directional, "generate_mode", self.fake_generate_mode(outputs)
            ):
                tune_decoding.tune(self.sample, None, None, None, args, None)
        self.assertTrue(metric.called)

    def test_mbr_runs_at_the_best_length_penalty(self) -> None:
        good = ["the dog runs", "a big cat", "red bird"]
        seen = []

        def generate_mode(sample, tokenizer, model, *, args, **kwargs):
            seen.append((args.length_penalty, args.mbr_candidates))
            return pd.Series(good, index=sample.index), {}

        args = decoding_args(length_penalties=[0.8, 1.2], target_col="english_sentence")
        args.mbr_candidates = 4
        with mock.patch.object(evaluate_directional, "generate_mode", generate_mode):
            results = tune_decoding.tune(self.sample, None, None, None, args, None)
        self.assertEqual(seen, [(0.8, 1), (1.2, 1), (0.8, 4)])
        self.assertEqual(results[-1]["mbr_candidates"], 4)

    def test_sample_is_fixed_and_per_language(self) -> None:
        rows = pd.DataFrame(
            {"lang_code": ["ami"] * 10 + ["tay"] * 3, "row_id": [str(i) for i in range(13)]}
        )
        args = SimpleNamespace(eval_samples=4, seed=7)
        first = tune_decoding.sample_validation(rows, args)
        second = tune_decoding.sample_validation(rows, args)
        self.assertEqual(first["row_id"].tolist(), second["row_id"].tolist())
        self.assertEqual(first["lang_code"].value_counts().to_dict(), {"ami": 4, "tay": 3})

    def test_test_split_is_refused(self) -> None:
        argv = [
            "tune_decoding.py", "--input", "x", "--tokenizer", "x", "--model", "x",
            "--corpus-manifest", "x", "--validation-report", "x", "--run-contract", "x",
            "--output-json", "x", "--target-lang", "english", "--direction", "f2en",
            "--split", "test",
        ]
        with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(SystemExit, "validation split only"):
            tune_decoding.main()


class DecodingConfigTests(unittest.TestCase):
    def apply(self, **config_overrides):
        args = decoding_args()
        with tempfile.TemporaryDirectory() as directory:
            args.decoding_config = tuning_file(directory, **config_overrides)
            decoding = evaluate_directional.apply_decoding_config(args, PROFILE, CONTRACT)
        return args, decoding

    def test_config_sets_decoding_and_is_recorded(self) -> None:
        args, decoding = self.apply()
        self.assertEqual((args.length_penalty, args.mbr_candidates), (1.2, 4))
        self.assertEqual(decoding["source"], "validation_tuned")
        self.assertEqual(decoding["tuned_split"], "validate")

    def test_mismatched_config_is_refused(self) -> None:
        cases = {
            "direction": {"direction": "f2zh"},
            "split": {"split": "test"},
            "checkpoint": {"contract": {**CONTRACT, "checkpoint_metadata_sha256": "other"}},
            "input": {"contract": {**CONTRACT, "input_sha256": "other"}},
            "fixed options": {"fixed_options": {**FIXED, "beam": 2}},
        }
        for name, override in cases.items():
            with self.subTest(name), self.assertRaises(SystemExit):
                self.apply(**override)

    def test_explicit_length_penalty_conflicts_with_config(self) -> None:
        args = decoding_args(length_penalty=0.5)
        with tempfile.TemporaryDirectory() as directory:
            args.decoding_config = tuning_file(directory)
            with self.assertRaisesRegex(SystemExit, "conflicts"):
                evaluate_directional.apply_decoding_config(args, PROFILE, CONTRACT)

    def test_evaluation_without_the_flag_keeps_profile_defaults(self) -> None:
        argv = [
            "evaluate_directional.py", "--input", "x", "--tokenizer", "x", "--model", "x",
            "--corpus-manifest", "x", "--validation-report", "x", "--run-contract", "x",
            "--output-csv", "x", "--output-json", "x", "--target-lang", "english", "--direction", "f2en",
        ]
        with mock.patch.object(sys, "argv", argv):
            args, profile = evaluate_directional.parse_args()
        self.assertIsNone(args.decoding_config)
        self.assertEqual(args.mbr_candidates, 1)
        self.assertEqual(args.length_penalty, profile["generation_defaults"]["length_penalty"])


if __name__ == "__main__":
    unittest.main()
