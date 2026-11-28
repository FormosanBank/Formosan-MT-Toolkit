from __future__ import annotations

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from external_benchmarks import (
    DIRECTIONS,
    MANIFEST_FILENAME,
    OUTPUT_FILENAMES,
    UPSTREAM_COMMIT,
    UPSTREAM_DRIVE_FOLDER_ID,
    UPSTREAM_LANGUAGES,
    audit_benchmark,
    convert_benchmark,
    download_benchmark,
    format_exposure_table,
    our_language_code,
    read_language_pairs,
    read_parallel_lines,
    score_benchmark,
)
from mt_common import FORMOSAN_CODES
from mt_metrics import bleu_tokenizer_for, score_translations

EXACT_SOURCE = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
EXACT_TARGET = "first second third fourth fifth sixth seventh eighth ninth tenth"
NEAR_SOURCE = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mus"
NEAR_TARGET = "first second third fourth fifth sixth seventh eighth ninth tenths"
OTHER_SOURCE = "one two three four five six seven eight nine ten eleven twelve"
OTHER_TARGET = "red orange yellow green blue indigo violet black white grey brown"
CLEAN_SOURCE = "completely unrelated sentence with novel tokens here now"
CLEAN_TARGET = "separate reference wording that shares nothing at all"


def write_tsv(path: Path, pairs: list[tuple[str, str]], *, header: tuple[str, str] = ("formosan", "mandarin")) -> None:
    lines = ["\t".join(header)]
    lines.extend(f"{formosan}\t{mandarin}" for formosan, mandarin in pairs)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def drive_page(items: list[list[object]]) -> str:
    payload = json.dumps([items], ensure_ascii=True)
    encoded = "".join(f"\\x{byte:02x}" for byte in payload.encode("ascii"))
    return f"<script>window['_DRIVE_ivd'] = '{encoded}';</script>"


def drive_fixture() -> tuple[dict[str, str], dict[str, bytes]]:
    folder = "application/vnd.google-apps.folder"
    binary = "application/octet-stream"
    root_url = f"https://drive.google.com/drive/folders/{UPSTREAM_DRIVE_FOLDER_ID}"
    language_url = "https://drive.google.com/drive/folders/ami-folder"
    parallel_url = "https://drive.google.com/drive/folders/parallel-folder"
    pages = {
        root_url: drive_page(
            [
                ["ami-folder", ["root"], "ami", folder],
                ["ais-folder", ["root"], "ais", folder],
            ]
        ),
        language_url: drive_page(
            [
                ["dictionaries-folder", ["ami"], "dictionaries", folder],
                ["parallel-folder", ["ami"], "parallel-data", folder],
            ]
        ),
        parallel_url: drive_page(
            [
                ["test-ami-id", ["parallel"], "test.ami", binary],
                ["test-cmn-id", ["parallel"], "test.cmn", binary],
                ["train-ami-id", ["parallel"], "train.ami", binary],
            ]
        ),
    }
    contents = {
        "test-ami-id": "kamay niya\nmuka tu\n".encode(),
        "test-cmn-id": "他的手\n你的臉\n".encode(),
    }
    return pages, contents


def make_archive(path: Path, members: dict[str, bytes], *, symlink: str | None = None) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        if symlink:
            info = tarfile.TarInfo(symlink)
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            archive.addfile(info)
    return path


def build_benchmark(directory: Path, pairs: list[tuple[str, str]]) -> tuple[Path, Path]:
    source = directory / "released"
    source.mkdir()
    write_tsv(source / "ais.tsv", pairs)
    output = directory / "benchmark"
    convert_benchmark(source, output, languages=["ais"])
    return output, source


def build_train(directory: Path, rows: list[tuple[str, str]]) -> Path:
    path = directory / "train.csv"
    pd.DataFrame(
        [
            {
                "lang_code": "szy",
                "formosan_sentence": formosan,
                "chinese_sentence": mandarin,
                "split": "train",
            }
            for formosan, mandarin in rows
        ]
    ).to_csv(path, index=False)
    return path


class LanguageMappingTests(unittest.TestCase):
    def test_every_released_language_maps_to_a_corpus_code(self) -> None:
        self.assertEqual(len(UPSTREAM_LANGUAGES), 16)
        for target, _ in UPSTREAM_LANGUAGES.values():
            self.assertIn(target, FORMOSAN_CODES)

    def test_nonstandard_and_merged_codes_are_explicit(self) -> None:
        self.assertEqual(our_language_code("ami"), "ami")
        self.assertEqual(our_language_code("ais"), "szy")
        self.assertEqual(our_language_code("sdq"), "trv")
        self.assertEqual(our_language_code("trv"), "trv")
        with self.assertRaises(SystemExit):
            our_language_code("unknown")


class ConversionTests(unittest.TestCase):
    def test_writes_both_directions_in_prediction_input_format(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pairs = [("kamay niya", "他的手"), ("muka tu", "你的臉")]
            benchmark, _ = build_benchmark(root, pairs)
            manifest = json.loads((benchmark / MANIFEST_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest["upstream"]["commit"], UPSTREAM_COMMIT)
            self.assertEqual(manifest["counts"]["total_pairs"], 2)
            self.assertEqual(manifest["counts"]["by_lang_code"], {"szy": 2})
            for direction in DIRECTIONS:
                frame = pd.read_csv(benchmark / OUTPUT_FILENAMES[direction], dtype=str, keep_default_na=False)
                self.assertEqual(
                    list(frame.columns),
                    [
                        "row_id",
                        "lang_code",
                        "upstream_lang",
                        "direction",
                        "split",
                        "src",
                        "ref",
                        "dialect",
                        "source_corpus",
                    ],
                )
                self.assertEqual(frame["direction"].tolist(), [direction, direction])
                self.assertEqual(frame["lang_code"].tolist(), ["szy", "szy"])
                self.assertEqual(frame["upstream_lang"].tolist(), ["ais", "ais"])
                self.assertEqual(frame["split"].tolist(), ["test", "test"])
                self.assertEqual(frame["row_id"].tolist(), ["zheng2024:ais:000001", "zheng2024:ais:000002"])
            forward = pd.read_csv(benchmark / OUTPUT_FILENAMES["f2zh"], dtype=str, keep_default_na=False)
            backward = pd.read_csv(benchmark / OUTPUT_FILENAMES["zh2f"], dtype=str, keep_default_na=False)
            self.assertEqual(forward["src"].iloc[0], pairs[0][0])
            self.assertEqual(forward["ref"].iloc[0], pairs[0][1])
            self.assertEqual(backward["src"].iloc[0], pairs[0][1])
            self.assertEqual(backward["ref"].iloc[0], pairs[0][0])

    def test_merged_seediq_and_truku_files_keep_upstream_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "released"
            source.mkdir()
            write_tsv(source / "sdq.tsv", [("seediq text", "賽德克語")])
            write_tsv(source / "trv.tsv", [("truku text", "太魯閣語")])
            manifest = convert_benchmark(source, root / "benchmark", languages=["sdq", "trv"])
            self.assertEqual(manifest["counts"]["by_lang_code"], {"trv": 2})
            frame = pd.read_csv(root / "benchmark" / OUTPUT_FILENAMES["f2zh"], dtype=str, keep_default_na=False)
            self.assertEqual(frame["upstream_lang"].tolist(), ["sdq", "trv"])
            self.assertEqual(frame["lang_code"].tolist(), ["trv", "trv"])

    def test_column_aliases_and_jsonl_are_supported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv_path = root / "ais.csv"
            csv_path.write_text(
                'source,target\n"kamay, niya","他的手"\n',
                encoding="utf-8",
            )
            jsonl_path = root / "bnn.jsonl"
            jsonl_path.write_text(
                json.dumps({"formosan": "kamay niya", "chinese": "他的手"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(read_language_pairs(csv_path), [("kamay, niya", "他的手")])
            self.assertEqual(read_language_pairs(jsonl_path), [("kamay niya", "他的手")])

    def test_invalid_source_rows_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "ais.tsv"
            path.write_text("formosan\tmandarin\nkamay\t\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                read_language_pairs(path)
            bad = root / "ais.txt"
            bad.write_text("kamay\t他的手\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                read_language_pairs(bad)

    def test_missing_language_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "released"
            source.mkdir()
            write_tsv(source / "ais.tsv", [("kamay niya", "他的手")])
            with self.assertRaises(SystemExit):
                convert_benchmark(source, root / "benchmark", languages=["ais", "bnn"])

    def test_aligned_line_files_are_paired_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "released" / "ami"
            source.mkdir(parents=True)
            (source / "test.ami").write_text("kamay niya\nmuka tu\n", encoding="utf-8")
            (source / "test.cmn").write_text("他的手\n你的臉\n", encoding="utf-8")
            self.assertEqual(
                read_parallel_lines(source / "test.ami", source / "test.cmn"),
                [("kamay niya", "他的手"), ("muka tu", "你的臉")],
            )
            manifest = convert_benchmark(root / "released", root / "benchmark", languages=["ami"])
            self.assertEqual(manifest["counts"]["total_pairs"], 2)
            self.assertEqual(
                [record["role"] for record in manifest["source_files"][0]["files"]],
                ["formosan", "mandarin"],
            )
            frame = pd.read_csv(root / "benchmark" / OUTPUT_FILENAMES["f2zh"], dtype=str, keep_default_na=False)
            self.assertEqual(frame["src"].tolist(), ["kamay niya", "muka tu"])
            self.assertEqual(frame["ref"].tolist(), ["他的手", "你的臉"])

    def test_aligned_line_files_must_have_equal_lengths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            formosan = root / "test.ami"
            mandarin = root / "test.cmn"
            formosan.write_text("kamay niya\nmuka tu\n", encoding="utf-8")
            mandarin.write_text("他的手\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                read_parallel_lines(formosan, mandarin)


class DownloadTests(unittest.TestCase):
    def test_download_fetches_repository_and_released_test_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = make_archive(
                root / "benchmark.tar.gz",
                {"formosan-main/README.md": b"documentation only\n"},
            )
            pages, contents = drive_fixture()

            def fake_fetch(url: str, timeout: float) -> str:
                self.assertIn(url, pages)
                return pages[url]

            def fake_download(url: str, destination: Path, timeout: float) -> dict[str, object]:
                file_id = url.rsplit("=", 1)[-1]
                data = contents[file_id]
                destination.write_bytes(data)
                return {
                    "url": url,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data),
                }

            manifest = download_benchmark(
                root / "download",
                archive_url=archive.as_uri(),
                languages=["ami"],
                fetch_text=fake_fetch,
                download_file=fake_download,
            )
            self.assertEqual(manifest["upstream"]["commit"], UPSTREAM_COMMIT)
            self.assertEqual(
                [record["path"] for record in manifest["repository"]["files"]],
                ["README.md"],
            )
            self.assertEqual(len(manifest["repository"]["archive"]["sha256"]), 64)
            self.assertEqual(manifest["released"]["languages"]["ami"]["rows"], 2)
            self.assertEqual(manifest["data_files"], ["ami/test.ami", "ami/test.cmn"])
            self.assertTrue((root / "download" / "download_manifest.json").is_file())
            converted = convert_benchmark(
                root / "download" / "source",
                root / "benchmark",
                languages=["ami"],
            )
            self.assertEqual(converted["counts"]["total_pairs"], 2)
            frame = pd.read_csv(root / "benchmark" / OUTPUT_FILENAMES["f2zh"], dtype=str, keep_default_na=False)
            self.assertEqual(frame["src"].tolist(), ["kamay niya", "muka tu"])
            self.assertEqual(frame["ref"].tolist(), ["他的手", "你的臉"])

    def test_download_requires_every_selected_drive_language(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = make_archive(
                root / "benchmark.tar.gz",
                {"formosan-main/README.md": b"documentation only\n"},
            )
            with self.assertRaises(SystemExit):
                download_benchmark(
                    root / "download",
                    archive_url=archive.as_uri(),
                    languages=["ami"],
                    fetch_text=lambda url, timeout: drive_page([]),
                    download_file=lambda url, destination, timeout: {},
                )

    def test_unsafe_archive_members_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def unexpected(*args, **kwargs):
                raise AssertionError("archive rejection must happen before any download")

            archive = make_archive(
                root / "benchmark.tar.gz",
                {"../escape.txt": b"outside\n"},
            )
            with self.assertRaises(SystemExit):
                download_benchmark(
                    root / "download",
                    archive_url=archive.as_uri(),
                    languages=["ami"],
                    fetch_text=unexpected,
                    download_file=unexpected,
                )
            self.assertFalse((root / "escape.txt").exists())
            symlink = make_archive(
                root / "symlink.tar.gz",
                {"formosan-main/README.md": b"documentation\n"},
                symlink="formosan-main/link",
            )
            with self.assertRaises(SystemExit):
                download_benchmark(
                    root / "download-symlink",
                    archive_url=symlink.as_uri(),
                    languages=["ami"],
                    fetch_text=unexpected,
                    download_file=unexpected,
                )


class ExposureAuditTests(unittest.TestCase):
    def test_exact_and_near_duplicate_rows_are_counted_per_language(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            benchmark, _ = build_benchmark(
                root,
                [(EXACT_SOURCE, EXACT_TARGET), (NEAR_SOURCE, NEAR_TARGET), (CLEAN_SOURCE, CLEAN_TARGET)],
            )
            train = build_train(root, [(EXACT_SOURCE, EXACT_TARGET), (OTHER_SOURCE, OTHER_TARGET)])
            report = audit_benchmark(
                benchmark,
                train,
                root / "exposure.json",
                pair_k=50,
                batch_size=64,
            )
            self.assertTrue(report["complete"])
            for direction in DIRECTIONS:
                counts = report["by_direction"][direction]["by_language"]["szy"]
                self.assertEqual(counts["rows"], 3)
                self.assertEqual(counts["train_rows"], 2)
                self.assertEqual(counts["exact_rows"], 1)
                self.assertEqual(counts["near_duplicate_rows"], 1)
                self.assertEqual(counts["exposed_rows"], 2)
                self.assertEqual(counts["unexposed_rows"], 1)
                self.assertIn("zheng2024:ais:000001", report["by_direction"][direction]["exposed_row_ids"])
                self.assertEqual(
                    report["by_direction"][direction]["unexposed_row_ids"],
                    ["zheng2024:ais:000003"],
                )
            table = format_exposure_table(report, "f2zh")
            self.assertIn("| `szy` | 3 | 2 | 1 | 1 | 2 | 1 |", table)


class ScoreTests(unittest.TestCase):
    def test_full_and_unexposed_subsets_use_the_direction_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            benchmark, _ = build_benchmark(
                root,
                [(EXACT_SOURCE, EXACT_TARGET), (NEAR_SOURCE, NEAR_TARGET), (CLEAN_SOURCE, CLEAN_TARGET)],
            )
            train = build_train(root, [(EXACT_SOURCE, EXACT_TARGET), (OTHER_SOURCE, OTHER_TARGET)])
            exposure = audit_benchmark(benchmark, train, root / "exposure.json", pair_k=50, batch_size=64)
            for direction in DIRECTIONS:
                frame = pd.read_csv(benchmark / OUTPUT_FILENAMES[direction], dtype=str, keep_default_na=False)
                frame["hyp_default"] = frame["ref"].str.replace("tenth", "tenths", regex=False)
                predictions = root / f"predictions_{direction}.csv"
                frame.to_csv(predictions, index=False)
                report = score_benchmark(predictions, root / "exposure.json", root / f"score_{direction}.json")
                self.assertEqual(report["direction"], direction)
                self.assertEqual(report["bleu_tokenize"], bleu_tokenizer_for(direction))
                self.assertEqual(report["full"]["samples"], 3)
                self.assertEqual(report["unexposed"]["samples"], 1)
                self.assertEqual(bleu_tokenizer_for(direction), "zh" if direction == "f2zh" else "13a")
                clean_rows = frame["row_id"].eq("zheng2024:ais:000003")
                expected = score_translations(
                    frame.loc[clean_rows, "hyp_default"].tolist(),
                    frame.loc[clean_rows, "ref"].tolist(),
                    sources=frame.loc[clean_rows, "src"].tolist(),
                    bleu_tokenize=bleu_tokenizer_for(direction),
                )
                for name in ("chrF++", "BLEU", "chrF2", "TER"):
                    self.assertAlmostEqual(report["unexposed"][name], expected[name])
                self.assertEqual(report["by_language"]["szy"]["full"]["samples"], 3)
                self.assertEqual(report["by_language"]["szy"]["unexposed"]["samples"], 1)
                self.assertEqual(exposure["by_direction"][direction]["rows"], 3)
                if direction == "f2zh":
                    frame.rename(columns={"hyp_default": "hyp"}).to_csv(
                        root / "predictions_hyp.csv",
                        index=False,
                    )
                    hyp_report = score_benchmark(
                        root / "predictions_hyp.csv",
                        root / "exposure.json",
                        root / "score_hyp.json",
                    )
                    self.assertEqual(hyp_report["full"]["samples"], 3)

    def test_predictions_with_different_references_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            benchmark, _ = build_benchmark(root, [(EXACT_SOURCE, EXACT_TARGET)])
            train = build_train(root, [(EXACT_SOURCE, EXACT_TARGET)])
            audit_benchmark(benchmark, train, root / "exposure.json", pair_k=50, batch_size=64)
            frame = pd.read_csv(benchmark / OUTPUT_FILENAMES["f2zh"], dtype=str, keep_default_na=False)
            frame["ref"] = "a different reference"
            predictions = root / "predictions.csv"
            frame.to_csv(predictions, index=False)
            with self.assertRaises(SystemExit):
                score_benchmark(predictions, root / "exposure.json", root / "score.json")

    def test_predictions_with_different_languages_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            benchmark, _ = build_benchmark(root, [(EXACT_SOURCE, EXACT_TARGET)])
            train = build_train(root, [(EXACT_SOURCE, EXACT_TARGET)])
            audit_benchmark(benchmark, train, root / "exposure.json", pair_k=50, batch_size=64)
            frame = pd.read_csv(benchmark / OUTPUT_FILENAMES["f2zh"], dtype=str, keep_default_na=False)
            frame["lang_code"] = "bnn"
            predictions = root / "predictions.csv"
            frame.to_csv(predictions, index=False)
            with self.assertRaises(SystemExit):
                score_benchmark(predictions, root / "exposure.json", root / "score.json")


if __name__ == "__main__":
    unittest.main()
