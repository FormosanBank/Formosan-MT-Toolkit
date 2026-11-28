from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import nllb_runtime as nllb
import numpy as np
import pandas as pd
import torch
from experiment_config import (
    DEFAULT_PROFILE,
    MILMMT_PROFILE,
    NLLB_1_3B_PROFILE,
    NLLB_3_3B_PROFILE,
    SHARED_SPLIT_FIELDS,
    load_corpus_pipeline_config,
    load_profile,
    target_split_ratios,
)
from mt_common import (
    language_sampling_probs,
    row_type_sampling_probs,
    special_tokens_from_corpus,
)
from setup_formosan_nllb200 import realign_embeddings
from support import add_mt_contract
from train_directional import (
    build_physical_batch,
    build_sampling,
    metric_improved,
    metric_value,
)
from training_data import (
    BilingualLexicon,
    augment_batch_lexicon,
    build_lexicon,
    prepare_data,
    substitute_lexicon_pair,
)


class TrainingSamplingTests(unittest.TestCase):
    def test_control_tokens_include_languages_and_dialects_only(self) -> None:
        tokens = special_tokens_from_corpus(pd.DataFrame({"dialect": ["Coastal", "Coastal", "Coastal"]}))
        self.assertIn("<src_ami>", tokens)
        self.assertIn("<to_eng>", tokens)
        self.assertIn("<dialect_coastal>", tokens)
        self.assertFalse(any(token.startswith("<dom_") for token in tokens))

    def test_language_temperature_sampling_uses_only_language_counts(self) -> None:
        probabilities = language_sampling_probs({"ami": 100, "ssf": 25}, 0.5)
        self.assertAlmostEqual(probabilities["ami"], 2 / 3)
        self.assertAlmostEqual(probabilities["ssf"], 1 / 3)

    def test_row_sampling_uses_only_explicit_structural_type(self) -> None:
        probabilities = row_type_sampling_probs(
            ["sentence", "sentence", "lexeme", "morpheme"],
            lexical_weight=0.25,
        )
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertAlmostEqual(probabilities[0], probabilities[2] * 4)
        self.assertAlmostEqual(probabilities[1], probabilities[3] * 4)

    def test_row_sampling_rejects_unknown_structural_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported row types"):
            row_type_sampling_probs(["sentence", "dictionary"], lexical_weight=0.25)


class LexiconAugmentationTests(unittest.TestCase):
    @staticmethod
    def make_lexicon(pairs: dict[str, str]) -> BilingualLexicon:
        entries = {headword: frozenset({translation}) for headword, translation in pairs.items()}
        return BilingualLexicon(
            entries=entries,
            pairs=tuple(sorted((headword, translation) for headword, translation in pairs.items())),
        )

    def test_lexicon_uses_only_train_split_lexeme_rows(self) -> None:
        frame = pd.DataFrame(
            {
                "lang_code": ["ami", "ami", "ami", "ami", "ami"],
                "formosan_sentence": ["loma", "nira", "talu", "ko", "sasa"],
                "english_sentence": ["house", "their", "three", "particle", "hut"],
                "row_type": ["lexeme", "lexeme", "lexeme", "morpheme", "lexeme"],
                "split": ["train", "validate", "test", "train", "train"],
            }
        )
        lexicon = build_lexicon(frame, "english_sentence")
        self.assertEqual(set(lexicon), {"ami"})
        self.assertEqual(
            lexicon["ami"].entries,
            {"loma": frozenset({"house"}), "sasa": frozenset({"hut"})},
        )
        self.assertEqual(
            lexicon["ami"].pairs,
            (("loma", "house"), ("sasa", "hut")),
        )

    def test_substitution_replaces_one_safe_pair(self) -> None:
        lexicon = self.make_lexicon({"loma": "house", "nira": "hut"})
        formosan, target, changed = substitute_lexicon_pair(
            "mako ko loma niyam.",
            "The house is big.",
            lexicon,
            target_lang="english",
            probability=1.0,
            rng=np.random.RandomState(0),
        )
        self.assertTrue(changed)
        self.assertEqual(formosan, "mako ko nira niyam.")
        self.assertEqual(target, "The hut is big.")

    def test_substitution_handles_chinese_target_without_spaces(self) -> None:
        lexicon = BilingualLexicon(
            entries={"loma": frozenset({"房子"}), "nira": frozenset({"小屋"})},
            pairs=(("loma", "房子"), ("nira", "小屋")),
        )
        formosan, target, changed = substitute_lexicon_pair(
            "mako ko loma.",
            "這是房子。",
            lexicon,
            target_lang="chinese",
            probability=1.0,
            rng=np.random.RandomState(0),
        )
        self.assertTrue(changed)
        self.assertEqual(formosan, "mako ko nira.")
        self.assertEqual(target, "這是小屋。")

    def test_substitution_skips_pairs_without_a_safe_replacement(self) -> None:
        only_pair = self.make_lexicon({"loma": "house"})
        self.assertEqual(
            substitute_lexicon_pair(
                "mako ko loma niyam.",
                "The house is big.",
                only_pair,
                target_lang="english",
                probability=1.0,
                rng=np.random.RandomState(0),
            ),
            ("mako ko loma niyam.", "The house is big.", False),
        )
        with_kalabu = self.make_lexicon({"loma": "house", "kalabu": "big"})
        self.assertEqual(
            substitute_lexicon_pair(
                "mako ko loma niyam.",
                "The house is big.",
                with_kalabu,
                target_lang="english",
                probability=1.0,
                rng=np.random.RandomState(0),
            ),
            ("mako ko loma niyam.", "The house is big.", False),
        )

    def test_substitution_probability_zero_leaves_pair_unchanged(self) -> None:
        lexicon = self.make_lexicon({"loma": "house", "nira": "hut"})
        self.assertEqual(
            substitute_lexicon_pair(
                "mako ko loma niyam.",
                "The house is big.",
                lexicon,
                target_lang="english",
                probability=0.0,
                rng=np.random.RandomState(0),
            ),
            ("mako ko loma niyam.", "The house is big.", False),
        )

    def test_batch_augmentation_refreshes_direction_text_columns(self) -> None:
        lexicon = self.make_lexicon({"loma": "house", "nira": "hut"})
        batch = pd.DataFrame(
            {
                "lang_code": ["ami", "ami"],
                "row_type": ["sentence", "lexeme"],
                "formosan_sentence": ["mako ko loma.", "loma"],
                "english_sentence": ["The house is big.", "house"],
                "src_text": ["The house is big.", "house"],
                "tgt_text": ["mako ko loma.", "loma"],
            }
        )
        augmented, count = augment_batch_lexicon(
            batch,
            direction="en2f",
            target_col="english_sentence",
            target_lang="english",
            lexicon=lexicon,
            probability=1.0,
        )
        self.assertEqual(count, 1)
        self.assertEqual(augmented.loc[0, "src_text"], "The hut is big.")
        self.assertEqual(augmented.loc[0, "tgt_text"], "mako ko nira.")
        self.assertEqual(augmented.loc[1, "src_text"], "house")
        self.assertEqual(batch.loc[0, "formosan_sentence"], "mako ko loma.")

    def test_prepare_data_omits_augmentation_contract_when_disabled(self) -> None:
        frame = pd.DataFrame(
            {
                "lang_code": ["ami", "ami", "ami", "ami"],
                "formosan_sentence": [
                    "mako ko loma niyam.",
                    "loma",
                    "mako ko loma nira.",
                    "mako ko loma talu.",
                ],
                "english_sentence": [
                    "This is our house.",
                    "house",
                    "This is their house.",
                    "This is three houses.",
                ],
                "row_id": ["ami-1", "ami-2", "ami-3", "ami-4"],
                "row_type": ["sentence", "lexeme", "sentence", "sentence"],
                "split": ["train", "train", "validate", "test"],
                "pivot_origin": ["original"] * 4,
                "source": ["repo/a.xml"] * 4,
                "dialect": ["Coastal"] * 4,
            }
        )

        class Runtime:
            MODEL_FAMILY = "nllb"

            def format_source(self, row, text, direction, *, target_lang, use_tags):
                return str(text)

            def task_spec(self, language, direction, *, target_lang):
                return language

            def validate_task(self, tokenizer, task):
                return None

        def args(enabled: bool, path: Path) -> SimpleNamespace:
            return SimpleNamespace(
                input=path,
                direction="f2en",
                target_lang="english",
                target_col="english_sentence",
                use_tags=False,
                validate_tags=False,
                validation_metadata_mode="default",
                lexical_row_sampling_weight=0.25,
                dialect_tag_dropout=0.25,
                seed=42,
                lexicon_augmentation=enabled,
                lexicon_augmentation_probability=0.2,
            )

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train.csv"
            add_mt_contract(frame).to_csv(path, index=False)
            disabled_train, _, disabled = prepare_data(args(False, path), tokenizer=None, runtime=Runtime())
            enabled_train, _, enabled = prepare_data(args(True, path), tokenizer=None, runtime=Runtime())
        self.assertNotIn("lexicon_augmentation", disabled)
        self.assertNotIn("joint_sampling", disabled)
        self.assertEqual(list(disabled_train), ["ami"])
        self.assertIsNone(disabled_train["ami"]["lexicon"])
        self.assertIsNotNone(enabled_train["ami"]["lexicon"])
        self.assertIn("lexicon_augmentation", enabled)
        self.assertEqual(
            enabled["lexicon_augmentation"]["headwords_by_language"],
            {"ami": 1},
        )
        self.assertEqual(
            enabled["lexicon_augmentation"]["lexicon_source"],
            "train-split lexeme rows only",
        )


class JointTrainingTests(unittest.TestCase):
    @staticmethod
    def joint_args(**overrides) -> SimpleNamespace:
        values = {
            "direction": "joint",
            "target_lang": "english",
            "target_col": "english_sentence",
            "use_tags": False,
            "validate_tags": False,
            "validation_metadata_mode": "default",
            "lexical_row_sampling_weight": 0.25,
            "dialect_tag_dropout": 0.25,
            "language_sampling_alpha": 0.5,
            "seed": 42,
            "lexicon_augmentation": False,
            "lexicon_augmentation_probability": 0.2,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    @staticmethod
    def fixture_frame(target_col: str, train_rows: int) -> pd.DataFrame:
        rows = []
        for index in range(train_rows):
            rows.append(
                {
                    "lang_code": "ami",
                    "formosan_sentence": f"mako ko loma {index}.",
                    "english_sentence": f"This is house {index}.",
                    "chinese_sentence": f"這是房子 {index}。",
                    "row_id": f"ami-{index}",
                    "row_type": "sentence",
                    "split": "train",
                    "pivot_origin": "original",
                    "source": "repo/a.xml",
                    "dialect": "Coastal",
                }
            )
        target_text = "This is their house." if target_col == "english_sentence" else "這是他們的房子。"
        for split, row_id in (("validate", "val"), ("test", "test")):
            rows.append(
                {
                    "lang_code": "ami",
                    "formosan_sentence": "mako ko loma nira.",
                    "english_sentence": target_text if target_col == "english_sentence" else "This is our house.",
                    "chinese_sentence": target_text if target_col == "chinese_sentence" else "這是我們的房子。",
                    "row_id": f"ami-{row_id}",
                    "row_type": "sentence",
                    "split": split,
                    "pivot_origin": "original",
                    "source": "repo/a.xml",
                    "dialect": "Coastal",
                }
            )
        return pd.DataFrame(rows)

    def test_joint_sampling_uses_direction_rows_and_alpha(self) -> None:
        train_by_lang = {
            "f2en:ami": {"df": pd.DataFrame({"x": range(2)}), "direction": "f2en"},
            "en2f:ami": {"df": pd.DataFrame({"x": range(2)}), "direction": "en2f"},
            "f2zh:ami": {"df": pd.DataFrame({"x": range(8)}), "direction": "f2zh"},
            "zh2f:ami": {"df": pd.DataFrame({"x": range(8)}), "direction": "zh2f"},
        }
        sampling = build_sampling(train_by_lang, 0.5, joint=True)
        self.assertEqual(sampling["directions"], ["f2en", "en2f", "f2zh", "zh2f"])
        english = np.sqrt(2) / (2 * np.sqrt(2) + 2 * np.sqrt(8))
        chinese = np.sqrt(8) / (2 * np.sqrt(2) + 2 * np.sqrt(8))
        np.testing.assert_allclose(
            sampling["direction_probs"],
            [english, english, chinese, chinese],
        )
        self.assertEqual(
            sampling["units_by_direction"]["f2zh"]["units"],
            ["f2zh:ami"],
        )
        np.testing.assert_allclose(
            sampling["units_by_direction"]["f2zh"]["probs"],
            [1.0],
        )

    def test_joint_batch_uses_each_direction_target_controls(self) -> None:
        class Tokenizer:
            pad_token_id = 0

        class Runtime:
            def __init__(self) -> None:
                self.calls: list[tuple[list[str], list[str], str]] = []

            def format_source(self, row, text, direction, *, target_lang, use_tags):
                return nllb.format_source(
                    row,
                    text,
                    direction,
                    target_lang=target_lang,
                    use_tags=use_tags,
                )

            def encode_batch(self, tokenizer, sources, targets, task, max_length, device):
                self.calls.append((list(sources), list(targets), task))
                width = 1
                encoded = {
                    "input_ids": torch.ones((len(sources), width), dtype=torch.long),
                    "attention_mask": torch.ones((len(sources), width), dtype=torch.long),
                }
                return encoded, torch.ones((len(sources), width), dtype=torch.long)

        common = {
            "lang_code": "ami",
            "dialect": "Coastal",
            "formosan_sentence": "mako ko loma.",
            "english_sentence": "This is our house.",
            "row_type": "sentence",
            "row_sampling_probs": np.array([1.0]),
            "target_col": "english_sentence",
            "target_lang": "english",
            "task": None,
        }
        train_by_lang = {
            "f2en:ami": {
                **common,
                "direction": "f2en",
                "task": "f2en-task",
                "df": pd.DataFrame([common | {"tgt_text": "This is our house."}]),
            },
            "en2f:ami": {
                **common,
                "direction": "en2f",
                "task": "en2f-task",
                "df": pd.DataFrame([common | {"tgt_text": "mako ko loma."}]),
            },
        }
        units_by_direction = {
            "f2en": {"units": ["f2en:ami"], "probs": np.array([1.0])},
            "en2f": {"units": ["en2f:ami"], "probs": np.array([1.0])},
        }

        def batch(direction_probs: np.ndarray) -> tuple[dict, "Runtime"]:
            runtime = Runtime()
            result = build_physical_batch(
                args=SimpleNamespace(
                    batch_size=2,
                    language_sampling_chunk_size=1,
                    use_tags=True,
                    dialect_tag_dropout=0.0,
                    lexicon_augmentation=False,
                    lexicon_augmentation_probability=0.2,
                    max_length=16,
                    direction="joint",
                    target_col="english_sentence",
                    target_lang="english",
                ),
                tokenizer=Tokenizer(),
                runtime=runtime,
                train_by_lang=train_by_lang,
                langs=[],
                probs=np.array([]),
                pin_memory=False,
                directions=["f2en", "en2f"],
                direction_probs=direction_probs,
                units_by_direction=units_by_direction,
            )
            return result, runtime

        result, runtime = batch(np.array([1.0, 0.0]))
        self.assertEqual(result["sampled_languages"], ["f2en:ami", "f2en:ami"])
        for sources, targets, task in runtime.calls:
            self.assertEqual(task, "f2en-task")
            self.assertTrue(sources[0].startswith("<to_eng> <src_ami> <dialect_coastal>"))
            self.assertEqual(targets[0], "This is our house.")

        result, runtime = batch(np.array([0.0, 1.0]))
        self.assertEqual(result["sampled_languages"], ["en2f:ami", "en2f:ami"])
        for sources, targets, task in runtime.calls:
            self.assertEqual(task, "en2f-task")
            self.assertTrue(sources[0].startswith("<to_ami> <src_eng> <dialect_coastal>"))
            self.assertEqual(targets[0], "mako ko loma.")

    def test_joint_prepare_data_mixes_all_four_directions(self) -> None:
        class Runtime:
            MODEL_FAMILY = "nllb"

            def normalize_control_metadata(self, frame, tokenizer, *, mode):
                return frame, {"dialect_fallback_rows": 0}

            def ensure_source_prefix_tokens(self, tokenizer, frame, direction, *, target_lang, use_tags):
                self.prefix_directions.add(direction)

            def __init__(self) -> None:
                self.prefix_directions: set[str] = set()

            def format_source(self, row, text, direction, *, target_lang, use_tags):
                return f"{direction} {text}"

            def task_spec(self, language, direction, *, target_lang):
                return (language, direction, target_lang)

            def validate_task(self, tokenizer, task):
                return None

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            english_path = root / "en.csv"
            chinese_path = root / "zh.csv"
            add_mt_contract(self.fixture_frame("english_sentence", 2)).to_csv(english_path, index=False)
            add_mt_contract(self.fixture_frame("chinese_sentence", 8)).to_csv(chinese_path, index=False)
            args = self.joint_args(
                input=english_path,
                input_zh=chinese_path,
                use_tags=True,
                validate_tags=True,
            )
            runtime = Runtime()
            train_by_lang, val_by_lang, report = prepare_data(args, tokenizer=None, runtime=runtime)

        self.assertEqual(
            sorted(train_by_lang),
            ["en2f:ami", "f2en:ami", "f2zh:ami", "zh2f:ami"],
        )
        self.assertEqual(sorted(val_by_lang), sorted(train_by_lang))
        self.assertEqual(report["direction"], "joint")
        self.assertEqual(
            report["target_columns"],
            {"english": "english_sentence", "chinese": "chinese_sentence"},
        )
        self.assertEqual(
            report["joint_sampling"]["direction_rows"],
            {"f2en": 2, "en2f": 2, "f2zh": 8, "zh2f": 8},
        )
        self.assertNotIn("lexicon_augmentation", report)
        self.assertEqual(
            report["train_by_unit"]["f2zh:ami"],
            8,
        )
        self.assertEqual(
            runtime.prefix_directions,
            {"f2en", "en2f", "f2zh", "zh2f"},
        )


class TrainingMetricTests(unittest.TestCase):
    def test_metric_direction_and_minimum_delta(self) -> None:
        self.assertTrue(metric_improved(20.1, 20.0, "chrF2", 0.05))
        self.assertFalse(metric_improved(20.01, 20.0, "chrF2", 0.05))
        self.assertTrue(metric_improved(1.8, 2.0, "mean_token_loss", 0.05))
        self.assertFalse(metric_improved(1.98, 2.0, "mean_token_loss", 0.05))
        self.assertTrue(metric_improved(49.0, 50.0, "TER", 0.05))
        self.assertTrue(metric_improved(49.0, 50.0, "macro_TER", 0.05))

    def test_macro_metric_weights_languages_equally(self) -> None:
        metrics = {
            "generation": {
                "global": {"chrF2": 80.0},
                "by_language": {
                    "ami": {"chrF2": 40.0},
                    "ssf": {"chrF2": 20.0},
                },
            }
        }
        self.assertEqual(metric_value(metrics, "chrF2"), 80.0)
        self.assertEqual(metric_value(metrics, "macro_chrF2"), 30.0)


class TokenizerSetupTests(unittest.TestCase):
    def test_recipe_is_pinned_to_train_only_standard_formosan_spm8k(self) -> None:
        profile = load_profile(DEFAULT_PROFILE)
        self.assertEqual(profile["tokenizer"]["default_spm_vocab"], 8192)
        self.assertEqual(profile["tokenizer"]["setup_splits"], ["train"])
        self.assertEqual(
            profile["tokenizer"]["training_columns"],
            ["formosan_sentence"],
        )
        self.assertEqual(profile["splits"]["tiers"], ["in_domain_hard"])
        self.assertEqual(
            profile["training_defaults"]["validation_metadata_mode"],
            "default",
        )
        self.assertEqual(len(profile["base_model"]["revision"]), 40)
        defaults = profile["training_defaults"]
        self.assertEqual(defaults["batch_size"], 32)
        self.assertEqual(defaults["grad_accum_steps"], 2)
        self.assertEqual(defaults["language_sampling_chunk_size"], 8)
        self.assertEqual(defaults["effective_batch_size"], 64)
        self.assertEqual(defaults["generation_eval_batch_size"], 32)
        self.assertEqual(
            defaults["batch_size"] // defaults["language_sampling_chunk_size"] * defaults["grad_accum_steps"],
            8,
        )

    def test_nllb_size_profiles_share_the_data_and_evaluation_contract(self) -> None:
        profiles = [
            load_profile(path)
            for path in (
                DEFAULT_PROFILE,
                NLLB_1_3B_PROFILE,
                NLLB_3_3B_PROFILE,
            )
        ]
        self.assertEqual(
            [profile["model_variant"] for profile in profiles],
            ["nllb-600m", "nllb-1.3b", "nllb-3.3b"],
        )
        self.assertEqual(
            [profile["base_model"] for profile in profiles],
            [
                {
                    "name": "facebook/nllb-200-distilled-600M",
                    "revision": "f8d333a098d19b4fd9a8b18f94170487ad3f821d",
                },
                {
                    "name": "facebook/nllb-200-1.3B",
                    "revision": "b0de46b488af0cf31749cd8da5ed3171e11b2309",
                },
                {
                    "name": "facebook/nllb-200-3.3B",
                    "revision": "1a07f7d195896b2114afcb79b7b57ab512e7b43e",
                },
            ],
        )
        baseline = profiles[0]
        for profile in profiles[1:]:
            self.assertEqual(profile["splits"], baseline["splits"])
            self.assertEqual(profile["tokenizer"], baseline["tokenizer"])
            self.assertEqual(
                profile["generation_defaults"],
                baseline["generation_defaults"],
            )
            self.assertEqual(profile["training_defaults"]["steps"], 300000)
            self.assertEqual(
                profile["training_defaults"]["effective_batch_size"],
                64,
            )
            self.assertEqual(
                profile["training_defaults"]["batch_size"]
                // profile["training_defaults"]["language_sampling_chunk_size"]
                * profile["training_defaults"]["grad_accum_steps"],
                8,
            )
            self.assertTrue(
                profile["training_defaults"]["gradient_checkpointing"]
            )
        self.assertEqual(
            [profile["training_defaults"]["batch_size"] for profile in profiles],
            [32, 16, 8],
        )
        self.assertEqual(
            [profile["training_defaults"]["grad_accum_steps"] for profile in profiles],
            [2, 4, 8],
        )
        self.assertEqual(
            len({profile["recipe_id"] for profile in profiles}),
            3,
        )

    def test_experiment_profile_rejects_variant_model_disagreement(self) -> None:
        profile = json.loads(NLLB_1_3B_PROFILE.read_text(encoding="utf-8"))
        profile["base_model"]["name"] = "facebook/nllb-200-3.3B"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "profile.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(
                SystemExit,
                "variant, family, and base model disagree",
            ):
                load_profile(path)

    def test_experiment_profiles_match_canonical_split_policy(self) -> None:
        pipeline_splits = load_corpus_pipeline_config()["splits"]
        profile_splits = load_profile(DEFAULT_PROFILE)["splits"]
        self.assertEqual(
            {field: profile_splits[field] for field in SHARED_SPLIT_FIELDS},
            {field: pipeline_splits[field] for field in SHARED_SPLIT_FIELDS},
        )
        self.assertEqual(
            target_split_ratios(pipeline_splits, "english"),
            {"train": 0.70, "validate": 0.10, "test": 0.20},
        )
        self.assertEqual(
            target_split_ratios(pipeline_splits, "chinese"),
            {"train": 0.85, "validate": 0.05, "test": 0.10},
        )

    def test_experiment_profile_rejects_split_policy_drift(self) -> None:
        profile = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
        profile["splits"]["ratios_by_target"]["english"]["test"] = 0.05
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "profile.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "split policies differ"):
                load_profile(path)

    def test_experiment_profile_rejects_unsupported_family(self) -> None:
        profile = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
        profile["model_family"] = "unsupported"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "profile.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "unsupported model_family"):
                load_profile(path)

    def test_milmmt_recipe_is_pinned_to_matched_native_sft(self) -> None:
        profile = load_profile(MILMMT_PROFILE)
        baseline = load_profile(DEFAULT_PROFILE)
        self.assertEqual(profile["model_family"], "milmmt")
        self.assertEqual(
            profile["base_model"],
            {
                "name": "xiaomi-research/MiLMMT-46-1B-v1.0",
                "revision": "4fc480b6c58dec29c159dcdf9fde0f6d5c354995",
            },
        )
        self.assertEqual(profile["tokenizer"], {"mode": "native"})
        self.assertEqual(profile["training_defaults"]["optimizer"], "adamw")
        self.assertEqual(profile["training_defaults"]["lr_scheduler"], "inverse_sqrt")
        self.assertEqual(profile["training_defaults"]["best_metric"], "chrF2")
        self.assertTrue(profile["training_defaults"]["use_tags"])
        self.assertEqual(profile["training_defaults"]["lexical_row_sampling_weight"], 0.25)
        self.assertFalse(profile["training_defaults"]["gradient_checkpointing"])
        self.assertTrue(profile["training_defaults"]["fused_optimizer"])
        self.assertEqual(profile["training_defaults"]["generation_eval_batch_size"], 16)
        self.assertEqual(
            profile["training_defaults"]["batch_size"]
            // profile["training_defaults"]["language_sampling_chunk_size"]
            * profile["training_defaults"]["grad_accum_steps"],
            8,
        )
        self.assertEqual(profile["generation_defaults"]["beam"], 4)
        comparison = profile["comparison"]
        self.assertEqual(
            comparison["sample_presentations"],
            profile["training_defaults"]["steps"] * profile["training_defaults"]["effective_batch_size"],
        )
        for field in comparison["matched_training_fields"]:
            self.assertEqual(
                profile["training_defaults"][field],
                baseline["training_defaults"][field],
            )
        for field in comparison["matched_generation_fields"]:
            self.assertEqual(
                profile["generation_defaults"][field],
                baseline["generation_defaults"][field],
            )

    def test_experiment_profile_rejects_invalid_language_chunk_geometry(self) -> None:
        profile = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
        profile["training_defaults"]["language_sampling_chunk_size"] = 7
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "profile.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "language sampling chunk"):
                load_profile(path)

    def test_embedding_realignment_uses_token_identity(self) -> None:
        class Tokenizer:
            unk_token_id = 0

            def __init__(self, vocab, pieces=None):
                self.vocab = vocab
                self.pieces = pieces or {}

            def get_vocab(self):
                return self.vocab

            def __len__(self):
                return len(self.vocab)

            def __call__(self, text, **_kwargs):
                return {"input_ids": self.pieces.get(text, [0])}

        class Model:
            def __init__(self):
                self.embedding = torch.nn.Embedding(5, 2)
                with torch.no_grad():
                    self.embedding.weight.copy_(
                        torch.tensor(
                            [
                                [0.0, 0.0],
                                [1.0, 1.0],
                                [2.0, 2.0],
                                [3.0, 3.0],
                                [4.0, 4.0],
                            ]
                        )
                    )

            def get_input_embeddings(self):
                return self.embedding

            def resize_token_embeddings(self, size):
                previous = self.embedding.weight.detach().clone()
                self.embedding = torch.nn.Embedding(size, 2)
                with torch.no_grad():
                    self.embedding.weight[: len(previous)].copy_(previous)
                return self.embedding

            def tie_weights(self):
                return None

        old = Tokenizer(
            {"<unk>": 0, "eng_Latn": 1, "shared": 2, "part_a": 3, "part_b": 4},
            {"newpiece": [3, 4]},
        )
        new = Tokenizer(
            {
                "shared": 0,
                "<unk>": 1,
                "eng_Latn": 2,
                "newpiece": 3,
                "ami_Latn": 4,
                "part_a": 5,
                "part_b": 6,
            }
        )
        model = Model()
        report = realign_embeddings(model, old, new, {"ami_Latn"})
        rows = model.get_input_embeddings().weight.detach()
        self.assertTrue(torch.equal(rows[0], torch.tensor([2.0, 2.0])))
        self.assertTrue(torch.equal(rows[3], torch.tensor([3.5, 3.5])))
        self.assertTrue(torch.equal(rows[4], torch.tensor([1.0, 1.0])))
        self.assertEqual(report["shared_tokens_realigned"], 5)
        self.assertEqual(report["new_piece_rows_initialized"], 1)
        self.assertEqual(report["formosan_language_rows_seeded_from_english"], 1)
