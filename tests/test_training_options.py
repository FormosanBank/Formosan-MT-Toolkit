from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from experiment_config import (
    DEFAULT_PROFILE,
    MILMMT_PROFILE,
    NLLB_1_3B_PROFILE,
    NLLB_3_3B_PROFILE,
    NLLB_DIALECT_PROFILE,
    load_profile,
)
from mt_common import dialect_balanced_probs, row_type_sampling_probs, single_word_mask
from setup_formosan_nllb200 import realign_embeddings
from test_target_characters import FakeModel, FakeTokenizer
from training_state import build_scheduler


def lr_at(name: str, step: int, warmup: int = 10, total: int = 100) -> float:
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = build_scheduler(optimizer, name, warmup, total)
    for _ in range(step):
        optimizer.step()
        scheduler.step()
    return scheduler.get_last_lr()[0]


class ScheduleTests(unittest.TestCase):
    def test_constant_warms_up_then_holds(self) -> None:
        self.assertAlmostEqual(lr_at("constant", 5), 0.5)
        self.assertAlmostEqual(lr_at("constant", 10), 1.0)
        self.assertAlmostEqual(lr_at("constant", 90), 1.0)

    def test_linear_decays_to_zero_at_total_steps(self) -> None:
        self.assertAlmostEqual(lr_at("linear", 5), 0.5)
        self.assertAlmostEqual(lr_at("linear", 10), 1.0)
        self.assertAlmostEqual(lr_at("linear", 55), 0.5)
        self.assertAlmostEqual(lr_at("linear", 100), 0.0)

    def test_inverse_sqrt_decays_after_warmup(self) -> None:
        self.assertAlmostEqual(lr_at("inverse_sqrt", 5), 0.5)
        self.assertAlmostEqual(lr_at("inverse_sqrt", 10), 1.0)
        self.assertAlmostEqual(lr_at("inverse_sqrt", 40), 0.5)

    def test_unknown_schedule_is_rejected(self) -> None:
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        with self.assertRaisesRegex(ValueError, "Unknown learning-rate schedule"):
            build_scheduler(optimizer, "cosine", 10, 100)

    def test_profiles_keep_their_current_schedule(self) -> None:
        for path in (DEFAULT_PROFILE, NLLB_1_3B_PROFILE, NLLB_3_3B_PROFILE):
            self.assertEqual(load_profile(path)["training_defaults"]["lr_scheduler"], "constant")
        self.assertEqual(load_profile(MILMMT_PROFILE)["training_defaults"]["lr_scheduler"], "inverse_sqrt")


class ProfileOptionTests(unittest.TestCase):
    def assert_rejected(self, edit) -> None:
        profile = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
        edit(profile)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "profile.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaises(SystemExit):
                load_profile(path)

    def test_defaults_leave_baseline_behavior_unchanged(self) -> None:
        for path in (DEFAULT_PROFILE, NLLB_1_3B_PROFILE, NLLB_3_3B_PROFILE, MILMMT_PROFILE):
            self.assertEqual(load_profile(path)["training_defaults"]["single_word_row_sampling_weight"], 1.0)
        self.assertEqual(load_profile(DEFAULT_PROFILE)["tokenizer"]["language_code_init_from"], "eng_Latn")

    def test_invalid_schedule_is_rejected(self) -> None:
        self.assert_rejected(lambda p: p["training_defaults"].update(lr_scheduler="cosine"))

    def test_invalid_single_word_weight_is_rejected(self) -> None:
        self.assert_rejected(lambda p: p["training_defaults"].update(single_word_row_sampling_weight=0))

    def test_dialect_profile_differs_from_the_baseline_only_in_dialect_handling(self) -> None:
        baseline, dialect = load_profile(DEFAULT_PROFILE), load_profile(NLLB_DIALECT_PROFILE)
        self.assertNotEqual(baseline["recipe_id"], dialect["recipe_id"])
        changed = {
            key
            for key in dialect["training_defaults"]
            if dialect["training_defaults"][key] != baseline["training_defaults"].get(key)
        }
        self.assertEqual(changed, {"dialect_sampling_alpha", "dialect_tag_dropout", "validation_metadata_mode"})
        for section in ("splits", "tokenizer", "base_model", "mt_standardization"):
            self.assertEqual(baseline[section], dialect[section])

    def test_invalid_dialect_alpha_is_rejected(self) -> None:
        self.assert_rejected(lambda p: p["training_defaults"].update(dialect_sampling_alpha=1.5))

    def test_missing_language_code_source_is_rejected(self) -> None:
        self.assert_rejected(lambda p: p["tokenizer"].pop("language_code_init_from"))


class SingleWordWeightTests(unittest.TestCase):
    TEXTS = ["tamu", "tamu kaku", "  ", "kaku!", "tamu"]
    TYPES = ["sentence", "sentence", "sentence", "sentence", "lexeme"]

    def test_detection_counts_one_text_unit(self) -> None:
        self.assertEqual(single_word_mask(self.TEXTS), [True, False, False, True, True])

    def test_default_weight_leaves_probabilities_unchanged(self) -> None:
        plain = row_type_sampling_probs(self.TYPES, 0.25)
        weighted = row_type_sampling_probs(self.TYPES, 0.25, self.TEXTS, 1.0)
        self.assertEqual(plain, weighted)

    def test_weight_applies_to_single_word_sentence_rows_only(self) -> None:
        probabilities = row_type_sampling_probs(self.TYPES, 0.25, self.TEXTS, 0.5)
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertAlmostEqual(probabilities[0], probabilities[1] * 0.5)
        self.assertAlmostEqual(probabilities[3], probabilities[0])
        self.assertAlmostEqual(probabilities[4], probabilities[1] * 0.25)

    def test_invalid_weight_and_length_mismatch_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            row_type_sampling_probs(self.TYPES, 0.25, self.TEXTS, 0.0)
        with self.assertRaisesRegex(ValueError, "match"):
            row_type_sampling_probs(self.TYPES, 0.25, self.TEXTS[:2], 0.5)


class DialectBalanceTests(unittest.TestCase):
    def test_alpha_one_changes_nothing(self) -> None:
        self.assertEqual(dialect_balanced_probs([0.5, 0.3, 0.2], ["a", "a", "b"], 1.0), [0.5, 0.3, 0.2])

    def test_dialect_shares_follow_the_exponent_and_rows_keep_their_ratio(self) -> None:
        balanced = dialect_balanced_probs([0.6, 0.2, 0.2], ["a", "a", "b"], 0.5)
        self.assertAlmostEqual(sum(balanced), 1.0)
        self.assertAlmostEqual((balanced[0] + balanced[1]) / balanced[2], 2.0)  # (0.8 / 0.2) ** 0.5
        self.assertAlmostEqual(balanced[0] / balanced[1], 3.0)

    def test_invalid_alpha_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            dialect_balanced_probs([1.0], ["a"], 2.0)


class LanguageCodeSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.weights = torch.tensor([[0.0, 0.0], [1.0, 1.0], [7.0, 8.0], [3.0, 4.0]])
        self.old = FakeTokenizer({"<unk>": 0, "eng_Latn": 1, "zho_Hant": 2, "a": 3})
        self.new = FakeTokenizer({**self.old.vocab, "ami_Latn": 4})

    def test_default_copies_english(self) -> None:
        model = FakeModel(self.weights)
        report = realign_embeddings(model, self.old, self.new, {"ami_Latn"})
        rows = model.get_input_embeddings().weight.detach()
        self.assertTrue(torch.equal(rows[4], self.weights[1]))
        self.assertEqual(report["formosan_language_rows_seeded"], 1)

    def test_named_code_is_copied(self) -> None:
        model = FakeModel(self.weights)
        realign_embeddings(model, self.old, self.new, {"ami_Latn"}, language_code_source="zho_Hant")
        rows = model.get_input_embeddings().weight.detach()
        self.assertTrue(torch.equal(rows[4], self.weights[2]))

    def test_unknown_code_is_rejected(self) -> None:
        with self.assertRaisesRegex(SystemExit, "not in the base tokenizer"):
            realign_embeddings(
                FakeModel(self.weights),
                self.old,
                self.new,
                {"ami_Latn"},
                language_code_source="xxx_Latn",
            )


if __name__ == "__main__":
    unittest.main()
