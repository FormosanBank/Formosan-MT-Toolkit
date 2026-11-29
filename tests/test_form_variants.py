from __future__ import annotations

import unittest

import pandas as pd
from build_experiment_splits import assign_variant_splits
from mt_common import add_normalized_columns
from split_similarity import NgramSimilarityIndex, SplitNgramIndexes
from support import add_mt_contract
from validate_experiment import validate_splits


def variant_frame() -> pd.DataFrame:
    rows = [
        {
            "row_id": "base-a",
            "lang_code": "ami",
            "formosan_sentence": "alpha beta gamma delta",
            "english_sentence": "one two three four",
            "source": "Fixture/XML/a.xml",
            "row_type": "sentence",
        },
        {
            "row_id": "var-a",
            "lang_code": "ami",
            "formosan_sentence": "alpha beta gamma deltaa",
            "english_sentence": "one two three four",
            "source": "Fixture/XML/a.xml",
            "row_type": "sentence",
            "variant_of": "base-a",
        },
        {
            "row_id": "base-b",
            "lang_code": "ami",
            "formosan_sentence": "epsilon zeta eta theta",
            "english_sentence": "five six seven eight",
            "source": "Fixture/XML/a.xml",
            "row_type": "sentence",
        },
        {
            "row_id": "var-b",
            "lang_code": "ami",
            "formosan_sentence": "epsilon zeta eta thetaa",
            "english_sentence": "five six seven eight",
            "source": "Fixture/XML/a.xml",
            "row_type": "sentence",
            "variant_of": "base-b",
        },
        {
            "row_id": "base-c",
            "lang_code": "ami",
            "formosan_sentence": "iota kappa lambda mu",
            "english_sentence": "nine ten eleven twelve",
            "source": "Fixture/XML/a.xml",
            "row_type": "sentence",
        },
        {
            "row_id": "var-c",
            "lang_code": "ami",
            "formosan_sentence": "unique words here now",
            "english_sentence": "nine ten eleven twelfe",
            "source": "Fixture/XML/a.xml",
            "row_type": "sentence",
            "variant_of": "base-a",
        },
    ]
    frame = add_mt_contract(pd.DataFrame(rows))
    frame["variant_of"] = frame.get(
        "variant_of",
        pd.Series("", index=frame.index),
    ).fillna("")
    return frame


def split_frame(frame: pd.DataFrame, split_values: list[str]) -> pd.Series:
    keyed = add_normalized_columns(
        frame,
        target_col="english_sentence",
        target_lang="english",
    )
    return pd.Series(split_values, index=keyed.index, dtype="object")


class VariantAssignmentTests(unittest.TestCase):
    def test_base_row_in_evaluation_keeps_variant_out_of_training(self) -> None:
        frame = variant_frame()
        split = split_frame(frame, ["train", "train", "test", "train", "test", "train"])
        keyed = add_normalized_columns(
            frame,
            target_col="english_sentence",
            target_lang="english",
        )
        indexes = SplitNgramIndexes(
            formosan=NgramSimilarityIndex(
                keyed,
                "_formosan_skeleton",
                by_language=True,
                threshold=0.95,
            ),
            target=NgramSimilarityIndex(
                keyed,
                "_target_skeleton",
                by_language=False,
                threshold=0.95,
            ),
        )
        assigned, base_excluded, near_excluded = assign_variant_splits(
            keyed,
            split,
            ngram_threshold=0.95,
            ngram_indexes=indexes,
        )

        self.assertEqual(assigned.loc[1], "train")
        self.assertEqual(assigned.loc[3], "excluded")
        self.assertEqual(assigned.loc[5], "excluded")
        self.assertEqual(base_excluded, {3})
        self.assertIn(5, near_excluded)
        self.assertNotIn(3, near_excluded)


class VariantValidationTests(unittest.TestCase):
    def frame(self) -> pd.DataFrame:
        rows = [
            {
                "row_id": "base-train",
                "lang_code": "ami",
                "formosan_sentence": "alpha beta gamma.",
                "english_sentence": "one two three.",
                "source": "Fixture/XML/a.xml",
                "row_type": "sentence",
                "pivot_origin": "original",
                "split": "train",
            },
            {
                "row_id": "base-test",
                "lang_code": "ami",
                "formosan_sentence": "delta epsilon zeta.",
                "english_sentence": "four five six.",
                "source": "Fixture/XML/a.xml",
                "row_type": "sentence",
                "pivot_origin": "original",
                "split": "test",
            },
            {
                "row_id": "base-validate",
                "lang_code": "ami",
                "formosan_sentence": "eta theta iota.",
                "english_sentence": "seven eight nine.",
                "source": "Fixture/XML/a.xml",
                "row_type": "sentence",
                "pivot_origin": "original",
                "split": "validate",
            },
            {
                "row_id": "var-train",
                "lang_code": "ami",
                "formosan_sentence": "alpha beta gammaa.",
                "english_sentence": "one two three.",
                "source": "Fixture/XML/a.xml",
                "row_type": "sentence",
                "pivot_origin": "original",
                "split": "train",
                "variant_of": "base-train",
            },
        ]
        frame = add_mt_contract(pd.DataFrame(rows))
        frame["variant_of"] = frame.get(
            "variant_of",
            pd.Series("", index=frame.index),
        ).fillna("")
        frame.loc[frame["row_id"].eq("var-train"), "mt_eval_eligible"] = False
        return frame

    def validate(self, frame: pd.DataFrame) -> dict:
        return validate_splits(
            frame,
            target_col="english_sentence",
            min_test_ratio=0,
            min_validate_ratio=0,
            min_test_rows=0,
            min_validate_rows=0,
            ngram_threshold=0.95,
            min_formosan_tokens=1,
            min_target_tokens=1,
            min_combined_tokens=2,
            min_punctuated_combined_tokens=2,
        )

    def test_variant_of_train_row_passes(self) -> None:
        validation = self.validate(self.frame())
        self.assertTrue(validation["ok"], validation)
        self.assertEqual(validation["variant_eval_rows"], 0)
        self.assertEqual(validation["variant_base_eval_rows"], 0)

    def test_variant_in_evaluation_fails(self) -> None:
        frame = self.frame()
        frame.loc[frame["row_id"].eq("var-train"), "split"] = "validate"
        validation = self.validate(frame)
        self.assertFalse(validation["ok"])
        self.assertEqual(validation["variant_eval_rows"], 1)

    def test_variant_of_evaluation_base_fails(self) -> None:
        frame = self.frame()
        frame.loc[frame["row_id"].eq("var-train"), "variant_of"] = "base-test"
        validation = self.validate(frame)
        self.assertFalse(validation["ok"])
        self.assertEqual(validation["variant_base_eval_rows"], 1)


if __name__ == "__main__":
    unittest.main()
