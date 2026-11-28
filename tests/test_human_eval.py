from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from human_eval import (
    KEY_COLUMNS,
    SHEET_COLUMNS,
    allocate_strata,
    main,
    select_segments,
    sign_test_pvalue,
    wilson_interval,
)

SOURCES = ("CorpusA", "CorpusB")
LENGTH_BINS = ("004_008", "009_016", "017_032")


def prediction_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for language, total in (("ami", 260), ("tay", 40)):
        for index in range(total):
            rows.append(
                {
                    "row_id": f"{language}-{index:04d}",
                    "lang_code": language,
                    "direction": "f2en",
                    "source_corpus": SOURCES[index % 2],
                    "length_bin": LENGTH_BINS[index % 3],
                    "src": f"formosan source {language} {index}",
                    "ref": f"english reference {language} {index}",
                    "hyp_default": f"baseline output {language} {index}",
                }
            )
    baseline = pd.DataFrame(rows)
    system = baseline.copy()
    system["hyp_default"] = [f"system output {index}" for index in range(len(system))]
    return baseline, system


def write_predictions(directory: Path) -> tuple[Path, Path]:
    baseline, system = prediction_frames()
    baseline_path = directory / "baseline.csv"
    system_path = directory / "system.csv"
    baseline.to_csv(baseline_path, index=False)
    system.to_csv(system_path, index=False)
    return baseline_path, system_path


def run(command: list[str]) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        main(command)


def expected_counts(sheet: pd.DataFrame, key: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Independently tally the unblinded preferences, overall and per language."""
    merged = sheet[["segment_id", "preference"]].merge(key, on="segment_id", validate="one_to_one")
    counts = {"overall": {"baseline_wins": 0, "system_wins": 0, "ties": 0, "unjudged": 0}}
    for language in sorted(merged["lang_code"].unique()):
        counts[str(language)] = {"baseline_wins": 0, "system_wins": 0, "ties": 0, "unjudged": 0}
    for row in merged.itertuples(index=False):
        preference = str(row.preference).strip().casefold()
        for scope in ("overall", str(row.lang_code)):
            if not preference:
                counts[scope]["unjudged"] += 1
            elif preference == "tie":
                counts[scope]["ties"] += 1
            else:
                winner = row.a_role if preference == "a" else row.b_role
                counts[scope][f"{winner}_wins"] += 1
    return counts


class AllocationTests(unittest.TestCase):
    def test_proportional_allocation_uses_largest_remainder(self) -> None:
        sizes = {("A", "x"): 10, ("A", "y"): 30, ("B", "x"): 20}
        allocation = allocate_strata(sizes, 30)
        self.assertEqual(sum(allocation.values()), 30)
        self.assertEqual(allocation, {("A", "x"): 5, ("A", "y"): 15, ("B", "x"): 10})
        for key, count in allocation.items():
            self.assertLessEqual(count, sizes[key])

    def test_allocation_takes_every_row_when_the_strata_are_small(self) -> None:
        sizes = {("A", "x"): 10, ("B", "y"): 5}
        self.assertEqual(allocate_strata(sizes, 120), sizes)
        self.assertEqual(allocate_strata(sizes, 0), {})


class ExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.baseline_path, self.system_path = write_predictions(self.directory)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_export_caps_and_stratifies_each_language(self) -> None:
        output = self.directory / "kit"
        run(
            [
                "export",
                "--baseline",
                str(self.baseline_path),
                "--system",
                str(self.system_path),
                "--output-dir",
                str(output),
                "--segments-per-language",
                "120",
                "--seed",
                "7",
            ]
        )
        sheet = pd.read_csv(output / "segments.csv", dtype=str, keep_default_na=False)
        key = pd.read_csv(output / "answer_key.csv", dtype=str, keep_default_na=False)
        self.assertEqual(list(sheet.columns), SHEET_COLUMNS)
        self.assertEqual(list(key.columns), KEY_COLUMNS)
        self.assertEqual(sheet["lang_code"].value_counts().to_dict(), {"ami": 120, "tay": 40})
        self.assertEqual(len(key), len(sheet))

        ami = key[key["lang_code"].eq("ami")]
        strata = ami.groupby(["source_corpus", "length_bin"]).size()
        self.assertEqual(set(strata.index), {(source, length) for source in SOURCES for length in LENGTH_BINS})
        full = prediction_frames()[0]
        population = full[full["lang_code"].eq("ami")].groupby(["source_corpus", "length_bin"]).size()
        for stratum, count in strata.items():
            self.assertGreater(count, 0)
            # Largest-remainder allocation lands on the floor or ceiling of the quota.
            self.assertLess(abs(count - population[stratum] * 120 / 260), 1.0)

    def test_export_is_seeded(self) -> None:
        first = self.directory / "first"
        second = self.directory / "second"
        other = self.directory / "other"
        for output, seed in ((first, "11"), (second, "11"), (other, "12")):
            run(
                [
                    "export",
                    "--baseline",
                    str(self.baseline_path),
                    "--system",
                    str(self.system_path),
                    "--output-dir",
                    str(output),
                    "--segments-per-language",
                    "50",
                    "--seed",
                    seed,
                ]
            )
        first_key = pd.read_csv(first / "answer_key.csv", dtype=str, keep_default_na=False)
        second_key = pd.read_csv(second / "answer_key.csv", dtype=str, keep_default_na=False)
        other_key = pd.read_csv(other / "answer_key.csv", dtype=str, keep_default_na=False)
        self.assertTrue(first_key.equals(second_key))
        self.assertNotEqual(set(first_key["row_id"]), set(other_key["row_id"]))

    def test_export_randomizes_and_records_the_system_order(self) -> None:
        output = self.directory / "kit"
        run(
            [
                "export",
                "--baseline",
                str(self.baseline_path),
                "--system",
                str(self.system_path),
                "--output-dir",
                str(output),
                "--segments-per-language",
                "120",
                "--seed",
                "3",
            ]
        )
        sheet = pd.read_csv(output / "segments.csv", dtype=str, keep_default_na=False)
        key = pd.read_csv(output / "answer_key.csv", dtype=str, keep_default_na=False)
        self.assertEqual(set(key["a_role"]), {"baseline", "system"})
        baseline, system = prediction_frames()
        merged = (
            sheet.merge(key, on="segment_id", validate="one_to_one")
            .merge(baseline[["row_id", "hyp_default"]], on="row_id", validate="one_to_one")
            .merge(
                system[["row_id", "hyp_default"]],
                on="row_id",
                validate="one_to_one",
                suffixes=("_baseline", "_system"),
            )
        )
        for row in merged.itertuples(index=False):
            expected_a = row.hyp_default_system if row.a_role == "system" else row.hyp_default_baseline
            expected_b = row.hyp_default_baseline if row.a_role == "system" else row.hyp_default_system
            self.assertEqual(row.output_a, expected_a)
            self.assertEqual(row.output_b, expected_b)
        self.assertNotIn("a_role", sheet.columns)

    def test_export_opens_in_excel_and_never_overwrites_a_kit(self) -> None:
        command = [
            "export",
            "--baseline",
            str(self.baseline_path),
            "--system",
            str(self.system_path),
            "--output-dir",
            str(self.directory / "kit"),
        ]
        run(command)
        segments = self.directory / "kit" / "segments.csv"
        completed = segments.read_bytes()
        self.assertTrue(completed.startswith(b"\xef\xbb\xbf"))
        with self.assertRaisesRegex(SystemExit, "already exists"):
            run([*command, "--seed", "9"])
        self.assertEqual(segments.read_bytes(), completed)

    def test_export_refuses_mismatched_predictions(self) -> None:
        system = pd.read_csv(self.system_path, dtype=str, keep_default_na=False)
        system.loc[0, "ref"] = "another reference"
        system.to_csv(self.system_path, index=False)
        with self.assertRaises(SystemExit):
            run(
                [
                    "export",
                    "--baseline",
                    str(self.baseline_path),
                    "--system",
                    str(self.system_path),
                    "--output-dir",
                    str(self.directory / "kit"),
                ]
            )


class ScoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.baseline_path, self.system_path = write_predictions(self.directory)
        self.kit = self.directory / "kit"
        run(
            [
                "export",
                "--baseline",
                str(self.baseline_path),
                "--system",
                str(self.system_path),
                "--output-dir",
                str(self.kit),
                "--segments-per-language",
                "30",
                "--seed",
                "5",
            ]
        )
        self.sheet = pd.read_csv(self.kit / "segments.csv", dtype=str, keep_default_na=False)
        self.key = pd.read_csv(self.kit / "answer_key.csv", dtype=str, keep_default_na=False)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def completed_sheet(self, preferences: list[str]) -> Path:
        sheet = self.sheet.copy()
        sheet["preference"] = preferences
        path = self.directory / "completed.csv"
        sheet.to_csv(path, index=False)
        return path

    def test_round_trip_unblinds_preferences_per_language(self) -> None:
        preferences = []
        for index in range(len(self.sheet)):
            if index % 10 == 9:
                preferences.append("")
            elif index % 3 == 0:
                preferences.append("a")
            elif index % 3 == 1:
                preferences.append("B")
            else:
                preferences.append("tie")
        completed = self.completed_sheet(preferences)
        report_path = self.directory / "preferences.json"
        run(["score", "--segments", str(completed), "--key", str(self.kit / "answer_key.csv"), "--output-json", str(report_path)])
        report = json.loads(report_path.read_text(encoding="utf-8"))
        expected = expected_counts(pd.read_csv(completed, dtype=str, keep_default_na=False), self.key)
        self.assertTrue(report["complete"])
        self.assertEqual(set(report["by_language"]), {"ami", "tay"})
        for scope, counts in expected.items():
            stats = report["overall"] if scope == "overall" else report["by_language"][scope]
            for name, value in counts.items():
                self.assertEqual(stats[name], value, (scope, name))
            decisive = counts["system_wins"] + counts["baseline_wins"]
            if decisive:
                self.assertAlmostEqual(stats["system_win_rate"], counts["system_wins"] / decisive)
                interval = stats["system_win_rate_95_ci"]
                self.assertLessEqual(0.0, interval[0])
                self.assertLessEqual(interval[0], interval[1])
                self.assertLessEqual(interval[1], 1.0)
                self.assertAlmostEqual(
                    stats["sign_test_p"],
                    sign_test_pvalue(counts["system_wins"], counts["baseline_wins"]),
                )
        self.assertGreater(report["overall"]["unjudged"], 0)

    def test_invalid_preference_is_rejected(self) -> None:
        preferences = ["A"] * len(self.sheet)
        preferences[4] = "maybe"
        completed = self.completed_sheet(preferences)
        with self.assertRaises(SystemExit):
            run(
                [
                    "score",
                    "--segments",
                    str(completed),
                    "--key",
                    str(self.kit / "answer_key.csv"),
                    "--output-json",
                    str(self.directory / "preferences.json"),
                ]
            )

    def test_missing_or_extra_segments_are_rejected(self) -> None:
        preferences = ["A"] * len(self.sheet)
        completed = self.completed_sheet(preferences)
        short = pd.read_csv(completed, dtype=str, keep_default_na=False).iloc[:-1]
        short_path = self.directory / "short.csv"
        short.to_csv(short_path, index=False)
        with self.assertRaises(SystemExit):
            run(
                [
                    "score",
                    "--segments",
                    str(short_path),
                    "--key",
                    str(self.kit / "answer_key.csv"),
                    "--output-json",
                    str(self.directory / "preferences.json"),
                ]
            )


class StatisticsTests(unittest.TestCase):
    def test_sign_test_matches_the_exact_binomial_tail(self) -> None:
        self.assertAlmostEqual(sign_test_pvalue(9, 1), 22 / 1024)
        self.assertAlmostEqual(sign_test_pvalue(5, 5), 1.0)
        self.assertEqual(sign_test_pvalue(0, 0), None)

    def test_wilson_interval_brackets_the_observed_rate(self) -> None:
        interval = wilson_interval(8, 10)
        self.assertLess(interval[0], 0.8)
        self.assertGreater(interval[1], 0.8)
        self.assertEqual(wilson_interval(0, 0), None)
        low = wilson_interval(0, 20)
        high = wilson_interval(20, 20)
        self.assertEqual(low[0], 0.0)
        self.assertGreater(low[1], 0.0)
        self.assertEqual(high[1], 1.0)
        self.assertLess(high[0], 1.0)


class SelectionTests(unittest.TestCase):
    def test_selection_samples_per_direction_and_language(self) -> None:
        baseline, system = prediction_frames()
        selected = select_segments(baseline, system, per_language=120, seed=42)
        self.assertEqual(selected["lang_code"].value_counts().to_dict(), {"ami": 120, "tay": 40})
        self.assertTrue(selected["a_role"].isin({"baseline", "system"}).all())


if __name__ == "__main__":
    unittest.main()
