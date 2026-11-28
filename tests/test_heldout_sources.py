from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import build_experiment_splits
import pandas as pd
import validate_experiment
from build_experiment_splits import (
    build_hard_split,
    build_heldout_source_split,
    materialize_full_rows,
)
from mt_common import add_normalized_columns
from split_allocation import select_withheld_sources
from support import add_mt_contract
from validate_experiment import validate_heldout_sources

SOURCE_SIZES = {
    "SourceA": 200,
    "SourceB": 120,
    "SourceC": 100,
    "SourceD": 80,
    "SourceE": 300,
}


def heldout_fixture() -> pd.DataFrame:
    rows = []
    for source, count in SOURCE_SIZES.items():
        for index in range(count):
            digest = hashlib.sha256(f"{source}:{index}".encode()).hexdigest()
            rows.append(
                {
                    "row_id": f"{source}-{index}",
                    "source_record_id": f"record-{source}-{index}",
                    "lang_code": "ami",
                    "formosan_sentence": " ".join(
                        digest[offset : offset + 4]
                        for offset in range(0, 20, 4)
                    ),
                    "english_sentence": " ".join(
                        digest[offset : offset + 4]
                        for offset in range(20, 40, 4)
                    ),
                    "source": f"FormosanBank/Corpora/{source}/XML/doc.xml",
                    "repository": "FormosanBank",
                    "repository_commit": "a" * 40,
                    "xml_path": f"Corpora/{source}/XML/doc.xml",
                    "xml_id": f"S-{index}",
                    "xml_element_index": index,
                    "kindOf": "standard",
                    "standard_origin": "provided",
                    "standard_after_qc_sha256": digest,
                    "qc_transform_id": f"transform-{source}-{index}",
                    "qc_revision": "b" * 40,
                    "dialect": "Test",
                    "row_type": "sentence",
                    "pivot_origin": "original",
                    "quality_flags": "",
                    "translation_kind": "",
                }
            )
    return add_mt_contract(pd.DataFrame(rows))


def build_in_domain(frame: pd.DataFrame):
    return build_hard_split(
        frame,
        target_col="english_sentence",
        test_ratio=0.20,
        val_ratio=0.10,
        seed=42,
        min_formosan_tokens=2,
        min_target_tokens=2,
        min_combined_tokens=6,
        min_punctuated_combined_tokens=5,
        min_test_rows=0,
        min_validate_rows=0,
        ngram_threshold=0.95,
        registry_in=None,
        preserve_internal=True,
        compact_policy=True,
    )


def build_heldout(frame: pd.DataFrame):
    return build_heldout_source_split(
        frame,
        target_col="english_sentence",
        test_ratio=0.20,
        seed=42,
        min_source_human_sentence_pairs=100,
        max_source_human_sentence_fraction=0.15,
        min_formosan_tokens=2,
        min_target_tokens=2,
        min_combined_tokens=6,
        min_punctuated_combined_tokens=5,
        max_eval_units_per_side=384,
        ngram_threshold=0.95,
    )


class HeldoutSourceSelectionTests(unittest.TestCase):
    def test_selection_respects_size_bounds_and_is_seeded(self) -> None:
        keyed = add_normalized_columns(
            heldout_fixture(),
            target_col="english_sentence",
            target_lang="english",
        )
        first = select_withheld_sources(
            keyed,
            seed=42,
            target_fractions={"ami": 0.20},
            min_source_human_sentence_pairs=100,
            max_source_human_sentence_fraction=0.15,
        )
        second = select_withheld_sources(
            keyed,
            seed=42,
            target_fractions={"ami": 0.20},
            min_source_human_sentence_pairs=100,
            max_source_human_sentence_fraction=0.15,
        )

        self.assertEqual(first, second)
        values = first["ami"]
        self.assertEqual(values["language_human_sentence_pairs"], 800)
        self.assertEqual(values["target_rows"], 160)
        self.assertEqual(set(values["sources"]), {"SourceB", "SourceC"})
        self.assertEqual(
            values["sources"]["SourceB"]["human_sentence_pairs"],
            120,
        )
        self.assertGreaterEqual(
            values["withheld_human_sentence_pairs"],
            values["target_rows"],
        )


class HeldoutSourceSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.in_domain = build_in_domain(heldout_fixture())
        cls.heldout = build_heldout(cls.in_domain[0])

    def test_withheld_sources_never_reach_train_or_validation(self) -> None:
        output, _, report = self.heldout
        withheld = set(report["withheld_sources"]["ami"]["sources"])
        self.assertEqual(withheld, {"SourceB", "SourceC"})
        for source in withheld:
            rows = output[output["_source_corpus"].eq(source)]
            self.assertEqual(int(rows["split"].eq("train").sum()), 0)
            self.assertEqual(int(rows["split"].eq("validate").sum()), 0)
            self.assertGreater(int(rows["split"].eq("test").sum()), 0)
        test = output[output["split"].eq("test")]
        self.assertTrue(test["_source_corpus"].isin(withheld).all())
        self.assertEqual(report["withheld_source_train_rows"], 0)
        self.assertEqual(report["withheld_source_validate_rows"], 0)
        self.assertEqual(report["non_withheld_test_rows"], 0)
        self.assertEqual(report["near_duplicate_train_eval_rows"], 0)
        self.assertEqual(report["near_duplicate_validate_test_rows"], 0)

    def test_independent_validator_accepts_clean_tier(self) -> None:
        output, _, report = self.heldout
        validation = validate_heldout_sources(
            output,
            target_col="english_sentence",
            withheld_sources=report["withheld_sources"],
            min_source_human_sentence_pairs=100,
            max_source_human_sentence_fraction=0.15,
            ngram_threshold=0.95,
            min_formosan_tokens=2,
            min_target_tokens=2,
            min_combined_tokens=6,
            min_punctuated_combined_tokens=5,
        )
        self.assertTrue(validation["ok"], validation)
        self.assertEqual(validation["withheld_source_train_rows"], 0)
        self.assertEqual(validation["withheld_source_validate_rows"], 0)
        self.assertEqual(validation["non_withheld_test_rows"], 0)

    def test_validator_rejects_withheld_row_in_train(self) -> None:
        output, _, report = self.heldout
        contaminated = output.copy()
        withheld_row = contaminated.index[
            contaminated["_source_corpus"].eq("SourceB")
            & contaminated["split"].eq("test")
        ][0]
        contaminated.loc[withheld_row, "split"] = "train"
        validation = validate_heldout_sources(
            contaminated,
            target_col="english_sentence",
            withheld_sources=report["withheld_sources"],
            min_source_human_sentence_pairs=100,
            max_source_human_sentence_fraction=0.15,
            ngram_threshold=0.95,
            min_formosan_tokens=2,
            min_target_tokens=2,
            min_combined_tokens=6,
            min_punctuated_combined_tokens=5,
        )
        self.assertFalse(validation["ok"])
        self.assertEqual(validation["withheld_source_train_rows"], 1)

    def test_validator_rejects_other_source_in_test(self) -> None:
        output, _, report = self.heldout
        contaminated = output.copy()
        train_row = contaminated.index[
            contaminated["_source_corpus"].eq("SourceA")
            & contaminated["split"].eq("train")
        ][0]
        contaminated.loc[train_row, "split"] = "test"
        validation = validate_heldout_sources(
            contaminated,
            target_col="english_sentence",
            withheld_sources=report["withheld_sources"],
            min_source_human_sentence_pairs=100,
            max_source_human_sentence_fraction=0.15,
            ngram_threshold=0.95,
            min_formosan_tokens=2,
            min_target_tokens=2,
            min_combined_tokens=6,
            min_punctuated_combined_tokens=5,
        )
        self.assertFalse(validation["ok"])
        self.assertEqual(validation["non_withheld_test_rows"], 1)

    def test_validator_rejects_out_of_bounds_source(self) -> None:
        output, _, report = self.heldout
        manifest = json.loads(json.dumps(report["withheld_sources"]))
        manifest["ami"]["sources"]["SourceB"]["human_sentence_pairs"] = 90
        validation = validate_heldout_sources(
            output,
            target_col="english_sentence",
            withheld_sources=manifest,
            min_source_human_sentence_pairs=100,
            max_source_human_sentence_fraction=0.15,
            ngram_threshold=0.95,
            min_formosan_tokens=2,
            min_target_tokens=2,
            min_combined_tokens=6,
            min_punctuated_combined_tokens=5,
        )
        self.assertFalse(validation["ok"])
        self.assertIn("ami", validation["source_size_violations"])


def leakage_fixture() -> pd.DataFrame:
    rows = []
    for source, count in {"SourceA": 30, "SourceB": 6, "SourceC": 4}.items():
        for index in range(count):
            formosan_material = "".join(
                hashlib.sha256(
                    f"{source}:{index}:formosan:{part}".encode()
                ).hexdigest()
                for part in range(15)
            )
            target_material = "".join(
                hashlib.sha256(
                    f"{source}:{index}:target:{part}".encode()
                ).hexdigest()
                for part in range(15)
            )
            rows.append(
                {
                    "row_id": f"{source}-{index}",
                    "lang_code": "ami",
                    "formosan_sentence": " ".join(
                        formosan_material[offset : offset + 4]
                        for offset in range(0, 240, 4)
                    ),
                    "english_sentence": " ".join(
                        target_material[offset : offset + 4]
                        for offset in range(0, 240, 4)
                    ),
                    "source": f"FormosanBank/Corpora/{source}/XML/doc.xml",
                    "dialect": "Test",
                    "row_type": "sentence",
                    "pivot_origin": "original",
                    "quality_flags": "",
                    "split": "train",
                }
            )
    frame = add_mt_contract(pd.DataFrame(rows))
    formosan_base = [f"a{index:03x}" for index in range(60)]
    target_base = [f"b{index:03x}" for index in range(60)]
    source_a = frame.index[frame["row_id"].eq("SourceA-0")][0]
    source_b = frame.index[frame["row_id"].eq("SourceB-0")][0]
    frame.loc[source_a, "formosan_sentence"] = " ".join(formosan_base)
    frame.loc[source_b, "formosan_sentence"] = " ".join(
        [*formosan_base[:30], "a02f", *formosan_base[31:]]
    )
    frame.loc[source_a, "english_sentence"] = " ".join(target_base)
    frame.loc[source_b, "english_sentence"] = " ".join(
        [*target_base[:30], "b02f", *target_base[31:]]
    )
    return frame


class HeldoutSourceLeakageTests(unittest.TestCase):
    def test_near_duplicate_train_row_is_removed_from_tier(self) -> None:
        frame = leakage_fixture()
        source_a = frame.index[frame["row_id"].eq("SourceA-0")][0]
        source_b = frame.index[frame["row_id"].eq("SourceB-0")][0]
        output, excluded, report = build_heldout_source_split(
            frame,
            target_col="english_sentence",
            test_ratio=0.20,
            seed=42,
            min_source_human_sentence_pairs=5,
            max_source_human_sentence_fraction=0.15,
            min_formosan_tokens=2,
            min_target_tokens=2,
            min_combined_tokens=6,
            min_punctuated_combined_tokens=5,
            max_eval_units_per_side=384,
            ngram_threshold=0.95,
        )

        self.assertEqual(set(report["withheld_sources"]["ami"]["sources"]), {"SourceB"})
        self.assertGreaterEqual(report["blocked_train_rows_near_heldout_test"], 1)
        self.assertEqual(excluded.loc[source_a, "split"], "excluded")
        self.assertEqual(
            excluded.loc[source_a, "exclusion_reason"],
            "near_duplicate_with_heldout_test",
        )
        self.assertEqual(output.loc[source_b, "split"], "test")
        self.assertEqual(report["near_duplicate_train_eval_rows"], 0)
        validation = validate_heldout_sources(
            output,
            target_col="english_sentence",
            withheld_sources=report["withheld_sources"],
            min_source_human_sentence_pairs=5,
            max_source_human_sentence_fraction=0.15,
            ngram_threshold=0.95,
            min_formosan_tokens=2,
            min_target_tokens=2,
            min_combined_tokens=6,
            min_punctuated_combined_tokens=5,
        )
        self.assertTrue(validation["ok"], validation)


    def test_sentence_copied_into_another_source_is_never_scored(self) -> None:
        frame = leakage_fixture()
        source_a = frame.index[frame["row_id"].eq("SourceA-0")][0]
        source_b = frame.index[frame["row_id"].eq("SourceB-0")][0]
        for column in ("formosan_sentence", "formosan_mt_standard", "mt_standard_sha256"):
            frame.loc[source_a, column] = frame.loc[source_b, column]
        output, excluded, report = build_heldout_source_split(
            frame,
            target_col="english_sentence",
            test_ratio=0.20,
            seed=42,
            min_source_human_sentence_pairs=5,
            max_source_human_sentence_fraction=0.15,
            min_formosan_tokens=2,
            min_target_tokens=2,
            min_combined_tokens=6,
            min_punctuated_combined_tokens=5,
            max_eval_units_per_side=384,
            ngram_threshold=0.95,
        )
        self.assertEqual(set(report["withheld_sources"]["ami"]["sources"]), {"SourceB"})
        self.assertEqual(output.loc[source_a, "split"], "train")
        self.assertNotIn(source_b, output.index)
        self.assertEqual(
            excluded.loc[source_b, "exclusion_reason"],
            "heldout_source_non_evaluation_row",
        )

    def test_source_without_test_rows_is_reported_but_an_empty_test_set_fails(self) -> None:
        frame = heldout_fixture()
        in_domain, *_ = build_in_domain(frame)
        output, _, report = build_heldout(in_domain)
        sources = report["withheld_sources"]["ami"]["sources"]
        self.assertGreater(len(sources), 1)
        dropped = sorted(sources)[0]

        def validate(rows: pd.DataFrame) -> dict:
            return validate_heldout_sources(
                rows,
                target_col="english_sentence",
                withheld_sources=report["withheld_sources"],
                min_source_human_sentence_pairs=100,
                max_source_human_sentence_fraction=0.15,
                ngram_threshold=0.95,
            )

        partial = validate(output[~output["source"].str.contains(f"/{dropped}/")])
        self.assertTrue(partial["ok"], partial)
        self.assertEqual(partial["missing_withheld_sources"], [f"ami/{dropped}"])
        self.assertFalse(validate(output[~output["split"].eq("test")])["ok"])


class HeldoutSourceSkipTests(unittest.TestCase):
    def test_language_without_eligible_source_is_recorded(self) -> None:
        output, _, report = build_heldout_source_split(
            leakage_fixture(),
            target_col="english_sentence",
            test_ratio=0.20,
            seed=42,
            min_source_human_sentence_pairs=10,
            max_source_human_sentence_fraction=0.05,
            min_formosan_tokens=2,
            min_target_tokens=2,
            min_combined_tokens=6,
            min_punctuated_combined_tokens=5,
            max_eval_units_per_side=384,
            ngram_threshold=0.95,
        )

        self.assertEqual(
            report["skipped_languages"],
            {"ami": "no_source_meets_size_bounds"},
        )
        self.assertEqual(report["withheld_sources"]["ami"]["sources"], {})
        self.assertEqual(int(output["split"].eq("test").sum()), 0)


class HeldoutSourceCliTests(unittest.TestCase):
    def run_main(self, input_csv: Path, output_dir: Path, tiers: str) -> None:
        argv = [
            "build_experiment_splits.py",
            "--input",
            str(input_csv),
            "--output-dir",
            str(output_dir),
            "--target-lang",
            "english",
            "--target-col",
            "english_sentence",
            "--output-prefix",
            "big_corpus_en",
            "--min-formosan-tokens",
            "2",
            "--min-target-tokens",
            "2",
            "--min-test-rows",
            "0",
            "--min-validate-rows",
            "0",
            "--ngram-jaccard-threshold",
            "0.95",
            "--tiers",
            tiers,
        ]
        with mock.patch.object(sys, "argv", argv):
            build_experiment_splits.main()

    def test_tier_off_by_default_keeps_in_domain_output_identical(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_csv = root / "big_corpus_en.csv"
            heldout_fixture().to_csv(input_csv, index=False)
            without = root / "without"
            with_tier = root / "with"
            self.run_main(input_csv, without, "in_domain_hard")
            self.run_main(
                input_csv,
                with_tier,
                "in_domain_hard,heldout_source",
            )

            default_csv = without / "big_corpus_en_in_domain_hard.csv"
            tier_csv = with_tier / "big_corpus_en_in_domain_hard.csv"
            self.assertEqual(
                default_csv.read_bytes(),
                tier_csv.read_bytes(),
            )
            self.assertFalse(
                (without / "big_corpus_en_heldout_source.csv").exists()
            )
            self.assertTrue(
                (with_tier / "big_corpus_en_heldout_source.csv").exists()
            )
            report = json.loads(
                (with_tier / "report_heldout_source.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                set(report["withheld_sources"]["ami"]["sources"]),
                {"SourceB", "SourceC"},
            )
            all_tiers = json.loads(
                (with_tier / "report_all_tiers.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                set(all_tiers["tiers"]),
                {"in_domain_hard", "heldout_source"},
            )

    def test_validate_experiment_cli_accepts_heldout_tier(self) -> None:
        frame = heldout_fixture()
        in_domain = build_in_domain(frame)
        output, _, report = build_heldout(in_domain[0])
        release = materialize_full_rows(frame, output)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "big_corpus_en_heldout_source.csv"
            report_path = root / "report_heldout_source.json"
            validation_path = root / "validation.json"
            release.drop(
                columns=[
                    column
                    for column in release.columns
                    if column.startswith("_")
                ]
            ).to_csv(csv_path, index=False)
            report_path.write_text(
                json.dumps(report),
                encoding="utf-8",
            )
            argv = [
                "validate_experiment.py",
                "--input",
                str(csv_path),
                "--target-lang",
                "english",
                "--target-col",
                "english_sentence",
                "--heldout-source-report",
                str(report_path),
                "--report",
                str(validation_path),
            ]
            with mock.patch.object(sys, "argv", argv):
                validate_experiment.main()
            payload = json.loads(validation_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["complete"], payload)
            self.assertEqual(
                payload["heldout_source_validation"][
                    "withheld_source_train_rows"
                ],
                0,
            )


if __name__ == "__main__":
    unittest.main()
