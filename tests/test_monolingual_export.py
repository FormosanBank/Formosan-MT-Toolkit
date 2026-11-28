from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from export_monolingual import evaluation_keys, export_language


def raw_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "row_id": "r1",
                "lang_code": "ami",
                "formosan_sentence": "maita ku su.",
                "formosan_mt_standard": "maita ku su.",
                "source": "Fixture/XML/ami.xml",
                "row_type": "sentence",
                "kindOf": "standard",
                "standard_namespace": "formosan-mt",
                "mt_normalization_status": "accepted",
                "mt_standard_profile": "fixture-profile",
                "mt_standard_profile_sha256": "a" * 64,
            },
            {
                "row_id": "r2",
                "lang_code": "ami",
                "formosan_sentence": "Maita ku su.",
                "formosan_mt_standard": "Maita ku su.",
                "source": "Fixture/XML/ami.xml",
                "row_type": "sentence",
                "kindOf": "standard",
                "standard_namespace": "formosan-mt",
                "mt_normalization_status": "accepted",
                "mt_standard_profile": "fixture-profile",
                "mt_standard_profile_sha256": "a" * 64,
            },
            {
                "row_id": "r3",
                "lang_code": "ami",
                "formosan_sentence": "maita ku su anini?",
                "formosan_mt_standard": "maita ku su anini?",
                "source": "Fixture/XML/ami.xml",
                "row_type": "sentence",
                "kindOf": "standard",
                "standard_namespace": "formosan-mt",
                "mt_normalization_status": "accepted",
                "mt_standard_profile": "fixture-profile",
                "mt_standard_profile_sha256": "a" * 64,
            },
            {
                "row_id": "r4",
                "lang_code": "ami",
                "formosan_sentence": "see http://example.com/maita",
                "formosan_mt_standard": "see http://example.com/maita",
                "source": "Fixture/XML/ami.xml",
                "row_type": "sentence",
                "kindOf": "standard",
                "standard_namespace": "formosan-mt",
                "mt_normalization_status": "accepted",
                "mt_standard_profile": "fixture-profile",
                "mt_standard_profile_sha256": "a" * 64,
            },
            {
                "row_id": "r5",
                "lang_code": "ami",
                "formosan_sentence": "malu cira.",
                "formosan_mt_standard": "malu cira.",
                "source": "Fixture/XML/ami.xml",
                "row_type": "sentence",
                "kindOf": "standard",
                "standard_namespace": "formosan-mt",
                "mt_normalization_status": "accepted",
                "mt_standard_profile": "fixture-profile",
                "mt_standard_profile_sha256": "a" * 64,
            },
        ]
    )


def write_split(root: Path, short: str, rows: list[dict[str, str]]) -> None:
    target = "en" if short == "en" else "zh"
    directory = root / f"splits_{short}_v1"
    directory.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(
        directory / f"big_corpus_{target}_in_domain_hard.csv",
        index=False,
    )


class MonolingualExportTests(unittest.TestCase):
    def test_export_excludes_validation_and_test_matches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            split_root = directory / "splits"
            write_split(
                split_root,
                "en",
                [
                    {
                        "lang_code": "ami",
                        "formosan_sentence": "MAITA KU SU ANINI?",
                        "split": "test",
                    },
                    {
                        "lang_code": "ami",
                        "formosan_sentence": "other sentence.",
                        "split": "train",
                    },
                ],
            )
            write_split(
                split_root,
                "zh",
                [
                    {
                        "lang_code": "ami",
                        "formosan_sentence": "malu cira.",
                        "split": "validate",
                    },
                ],
            )
            raw_path = directory / "monolingual_ami.csv"
            raw_rows().to_csv(raw_path, index=False)

            keys, counts = evaluation_keys(split_root)
            report = export_language(
                raw_path,
                directory / "monolingual_ami.out.csv",
                keys["ami"],
                keep_redactions=False,
                max_units_per_side=384,
            )
            output = pd.read_csv(
                directory / "monolingual_ami.out.csv",
                dtype=str,
                keep_default_na=False,
            )

            self.assertEqual(counts, {"english": 1, "chinese": 1})
            self.assertEqual(report["eval_overlap_rows"], 2)
            self.assertEqual(report["duplicate_rows"], 1)
            self.assertEqual(report["output_rows"], 1)
            self.assertEqual(list(output["row_id"]), ["r1"])
            self.assertEqual(output.loc[0, "formosan_sentence"], "maita ku su.")
            self.assertTrue(report["eval_exclusion_applied"])
            self.assertTrue(report["complete"])
            self.assertEqual(
                report["reason_counts"],
                {"quarantine:url": 1},
            )

    def test_export_handles_a_language_with_no_sentences(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            raw_path = directory / "monolingual_ami.csv"
            raw_rows().iloc[0:0].to_csv(raw_path, index=False)
            report = export_language(
                raw_path,
                directory / "monolingual_ami.out.csv",
                set(),
                keep_redactions=False,
                max_units_per_side=384,
            )
            self.assertEqual(report["language"], "ami")
            self.assertEqual(report["output_rows"], 0)
            self.assertTrue((directory / "monolingual_ami.out.csv").is_file())

    def test_export_rejects_conflicting_languages_in_one_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            raw_path = directory / "monolingual_mixed.csv"
            frame = raw_rows()
            frame.loc[0, "lang_code"] = "bnn"
            frame.to_csv(raw_path, index=False)
            with self.assertRaisesRegex(SystemExit, "one Formosan language"):
                export_language(
                    raw_path,
                    directory / "out.csv",
                    set(),
                    keep_redactions=False,
                    max_units_per_side=384,
                )


if __name__ == "__main__":
    unittest.main()
