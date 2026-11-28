#!/usr/bin/env python3
"""Download, convert, audit, and score the Zheng et al. 2024 benchmark.

The upstream GitHub repository contains documentation only. The released
Formosan-Mandarin sentence files live in an unversioned Google Drive folder and
carry no declared license, so download and conversion are separate steps.
``download`` records the pinned repository archive and fetches the released
Drive test files. ``convert`` reads that directory and writes the benchmark in
our prediction-input format. The benchmark is evaluation-only and never enters
training data.
"""

from __future__ import annotations

import argparse
import codecs
import csv
import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from audit_corpus_exposure import build_tame_config
from columnar_io import write_csv_atomic
from experiment_config import read_csv_or_columnar, sha256_file, stable_json_hash
from mt_common import write_json
from mt_metrics import METRIC_NAMES, bleu_tokenizer_for, sentence_statistics
from tame_mt import TameScorer

UPSTREAM_REPOSITORY = "https://github.com/francisdzheng/formosan-mandarin"
UPSTREAM_COMMIT = "d2b1f772dec913a26090c84cd3b04823e7f0368d"
UPSTREAM_ARCHIVE_URL = f"https://codeload.github.com/francisdzheng/formosan-mandarin/tar.gz/{UPSTREAM_COMMIT}"
UPSTREAM_DRIVE_FOLDER_ID = "1PIzB292l9TVAnIPI5Dp8zpkOsUPxyICr"
UPSTREAM_DATA_URL = f"https://drive.google.com/drive/folders/{UPSTREAM_DRIVE_FOLDER_ID}"
UPSTREAM_LICENSE = None
BENCHMARK_SOURCE = "Formosan-Zheng-ACL-2024"
DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
DRIVE_PARALLEL_DATA_FOLDER = "parallel-data"
DRIVE_MANDARIN_TEST_FILE = "test.cmn"
DRIVE_DOWNLOAD_URL = "https://drive.google.com/uc?export=download&id={file_id}"
MANIFEST_FILENAME = "benchmark_manifest.json"
DOWNLOAD_MANIFEST_FILENAME = "download_manifest.json"
OUTPUT_FILENAMES = {
    "f2zh": "zheng2024_f2zh.csv",
    "zh2f": "zheng2024_zh2f.csv",
}
DIRECTIONS = tuple(OUTPUT_FILENAMES)
F2ZH = "f2zh"
ZH2F = "zh2f"
HIGH_THRESHOLD = 0.95
DIAGNOSTIC_THRESHOLDS = (0.70, 0.85, 0.95)
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
SUPPORTED_SUFFIXES = (".tsv", ".csv", ".jsonl")

# Upstream code to the corpus language code and the upstream English name.
# ``sdq`` (Seediq) and ``trv`` (Truku) share our ``trv`` code, so rows keep
# ``upstream_lang`` to stay distinguishable.
UPSTREAM_LANGUAGES = {
    "ami": ("ami", "Amis"),
    "ais": ("szy", "Sakizaya"),
    "bnn": ("bnn", "Bunun"),
    "ckv": ("ckv", "Kavalan"),
    "dru": ("dru", "Rukai"),
    "pwn": ("pwn", "Paiwan"),
    "pyu": ("pyu", "Puyuma"),
    "sdq": ("trv", "Seediq"),
    "ssf": ("ssf", "Thao"),
    "sxr": ("sxr", "Saaroa"),
    "tao": ("tao", "Yami"),
    "tay": ("tay", "Atayal"),
    "trv": ("trv", "Truku"),
    "tsu": ("tsu", "Tsou"),
    "xnb": ("xnb", "Kanakanavu"),
    "xsy": ("xsy", "Saisiyat"),
}

FORMOSAN_COLUMN_ALIASES = ("formosan", "formosan_sentence", "source", "src")
MANDARIN_COLUMN_ALIASES = (
    "mandarin",
    "mandarin_sentence",
    "chinese",
    "chinese_sentence",
    "target",
    "ref",
)


def upstream_record() -> dict[str, object]:
    """Return the pinned source record used in every report."""
    return {
        "repository": UPSTREAM_REPOSITORY,
        "commit": UPSTREAM_COMMIT,
        "archive_url": UPSTREAM_ARCHIVE_URL,
        "data_url": UPSTREAM_DATA_URL,
        "license": UPSTREAM_LICENSE,
        "license_note": (
            "The pinned repository declares no license."
            if UPSTREAM_LICENSE is None
            else "Declared in the pinned repository."
        ),
        "benchmark_source": BENCHMARK_SOURCE,
    }


def our_language_code(upstream_code: str) -> str:
    try:
        return UPSTREAM_LANGUAGES[upstream_code][0]
    except KeyError as exc:
        raise SystemExit(f"Unknown upstream language code: {upstream_code}") from exc


def _clean_text(value: object, path: Path, line: int, label: str) -> str:
    text = " ".join(str(value).split())
    if not text:
        raise SystemExit(f"{path}:{line}: empty {label} text")
    return text


def _row_is_empty(record: dict) -> bool:
    for key, value in record.items():
        if key is None:
            return False
        if (value or "").strip():
            return False
    return True


def _resolve_column(
    fieldnames: Sequence[str],
    explicit: str | None,
    aliases: tuple[str, ...],
    label: str,
    path: Path,
) -> str:
    if explicit:
        for name in fieldnames:
            if name.casefold() == explicit.casefold():
                return name
        raise SystemExit(f"{path}: missing explicit {label} column {explicit!r}")
    normalized = {name.strip().casefold(): name for name in fieldnames}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    raise SystemExit(
        f"{path}: cannot find a {label} column; expected one of {list(aliases)}, found {fieldnames}"
    )


def _read_delimited(
    path: Path,
    formosan_column: str | None,
    mandarin_column: str | None,
) -> list[tuple[str, str]]:
    delimiter = "," if path.suffix.lower() == ".csv" else "\t"
    pairs: list[tuple[str, str]] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if not reader.fieldnames:
            raise SystemExit(f"{path}: missing header row")
        formosan_key = _resolve_column(
            reader.fieldnames,
            formosan_column,
            FORMOSAN_COLUMN_ALIASES,
            "Formosan",
            path,
        )
        mandarin_key = _resolve_column(
            reader.fieldnames,
            mandarin_column,
            MANDARIN_COLUMN_ALIASES,
            "Mandarin",
            path,
        )
        for line_number, record in enumerate(reader, start=2):
            if _row_is_empty(record):
                continue
            formosan = _clean_text(record.get(formosan_key), path, line_number, "Formosan")
            mandarin = _clean_text(record.get(mandarin_key), path, line_number, "Mandarin")
            pairs.append((formosan, mandarin))
    return pairs


def _read_jsonl(
    path: Path,
    formosan_column: str | None,
    mandarin_column: str | None,
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise SystemExit(f"{path}:{line_number}: expected a JSON object")
            formosan_key = _resolve_column(
                list(record),
                formosan_column,
                FORMOSAN_COLUMN_ALIASES,
                "Formosan",
                path,
            )
            mandarin_key = _resolve_column(
                list(record),
                mandarin_column,
                MANDARIN_COLUMN_ALIASES,
                "Mandarin",
                path,
            )
            formosan = _clean_text(record.get(formosan_key), path, line_number, "Formosan")
            mandarin = _clean_text(record.get(mandarin_key), path, line_number, "Mandarin")
            pairs.append((formosan, mandarin))
    return pairs


def read_language_pairs(
    path: Path,
    formosan_column: str | None = None,
    mandarin_column: str | None = None,
) -> list[tuple[str, str]]:
    """Read one released language file as Formosan/Mandarin pairs."""
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise SystemExit(f"{path}: unsupported file type; use one of {list(SUPPORTED_SUFFIXES)}")
    if path.suffix.lower() == ".jsonl":
        pairs = _read_jsonl(path, formosan_column, mandarin_column)
    else:
        pairs = _read_delimited(path, formosan_column, mandarin_column)
    if not pairs:
        raise SystemExit(f"{path}: no sentence pairs found")
    return pairs


def read_parallel_lines(formosan_path: Path, mandarin_path: Path) -> list[tuple[str, str]]:
    """Read the released aligned ``test.<code>`` and ``test.cmn`` line files."""
    with formosan_path.open(encoding="utf-8-sig") as formosan_handle:
        formosan_lines = formosan_handle.read().splitlines()
    with mandarin_path.open(encoding="utf-8-sig") as mandarin_handle:
        mandarin_lines = mandarin_handle.read().splitlines()
    if len(formosan_lines) != len(mandarin_lines):
        raise SystemExit(
            f"Parallel test files have different line counts: "
            f"{formosan_path}={len(formosan_lines)}, {mandarin_path}={len(mandarin_lines)}"
        )
    pairs = [
        (
            _clean_text(formosan, formosan_path, line_number, "Formosan"),
            _clean_text(mandarin, mandarin_path, line_number, "Mandarin"),
        )
        for line_number, (formosan, mandarin) in enumerate(
            zip(formosan_lines, mandarin_lines, strict=True),
            start=1,
        )
    ]
    if not pairs:
        raise SystemExit(f"{formosan_path}: no sentence pairs found")
    return pairs


def _parse_language_selection(value: str | None) -> list[str]:
    if not value:
        return list(UPSTREAM_LANGUAGES)
    codes = list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    if not codes:
        raise SystemExit("--languages selected no language codes")
    unknown = sorted(set(codes) - set(UPSTREAM_LANGUAGES))
    if unknown:
        raise SystemExit(f"Unknown upstream language codes: {unknown}")
    return codes


def _parse_file_overrides(values: list[str] | None) -> dict[str, Path]:
    overrides: dict[str, Path] = {}
    for value in values or []:
        if "=" not in value:
            raise SystemExit(f"--file expects CODE=PATH, found {value!r}")
        code, raw_path = value.split("=", 1)
        code = code.strip()
        if code not in UPSTREAM_LANGUAGES:
            raise SystemExit(f"Unknown upstream language code in --file: {code}")
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise SystemExit(f"Missing source file for {code}: {path}")
        overrides[code] = path
    return overrides


def discover_source_files(
    source_dir: Path,
    languages: list[str],
    overrides: dict[str, Path] | None = None,
) -> dict[str, Path | tuple[Path, Path]]:
    """Find one released test source per requested upstream language.

    A source is either the released pair of aligned line files or a single
    table with header columns.
    """
    if not source_dir.is_dir():
        raise SystemExit(f"Benchmark source directory is missing: {source_dir}")
    overrides = overrides or {}
    discovered: dict[str, Path | tuple[Path, Path]] = {}
    for code in languages:
        if code in overrides:
            discovered[code] = overrides[code]
            continue
        raw_formosan = source_dir / code / f"test.{code}"
        raw_mandarin = source_dir / code / DRIVE_MANDARIN_TEST_FILE
        raw_existing = [path for path in (raw_formosan, raw_mandarin) if path.is_file()]
        candidates: list[Path] = []
        for suffix in SUPPORTED_SUFFIXES:
            candidates.extend(
                [
                    source_dir / f"{code}{suffix}",
                    source_dir / f"{code}_test{suffix}",
                    source_dir / code / f"test{suffix}",
                    source_dir / code / f"{code}_test{suffix}",
                ]
            )
        existing = sorted({path.resolve() for path in candidates if path.is_file()})
        if raw_existing and existing:
            raise SystemExit(
                f"Both aligned line files and table files found for upstream language {code}; "
                "keep only one layout"
            )
        if raw_existing:
            if len(raw_existing) != 2:
                raise SystemExit(
                    f"Aligned line files for {code} are incomplete; expected "
                    f"{raw_formosan} and {raw_mandarin}"
                )
            discovered[code] = (raw_formosan, raw_mandarin)
            continue
        if not existing:
            raise SystemExit(
                f"No test file found for upstream language {code} under {source_dir}; "
                "pass --file CODE=PATH or --languages"
            )
        if len(existing) > 1:
            raise SystemExit(
                f"Multiple test files found for upstream language {code}: "
                f"{[str(path) for path in existing]}; pass --file CODE=PATH"
            )
        discovered[code] = existing[0]
    return discovered


def convert_benchmark(
    source_dir: Path,
    output_dir: Path,
    *,
    languages: list[str] | None = None,
    overrides: dict[str, Path] | None = None,
    formosan_column: str | None = None,
    mandarin_column: str | None = None,
) -> dict[str, object]:
    """Write f2zh and zh2f prediction-input CSVs from released files."""
    selected = languages or list(UPSTREAM_LANGUAGES)
    files = discover_source_files(source_dir, selected, overrides)
    rows: list[dict[str, str]] = []
    source_records: list[dict[str, object]] = []
    by_upstream: dict[str, int] = {}
    for upstream in selected:
        source = files[upstream]
        if isinstance(source, tuple):
            formosan_path, mandarin_path = source
            pairs = read_parallel_lines(formosan_path, mandarin_path)
            file_records = [
                {
                    "path": str(formosan_path),
                    "sha256": sha256_file(formosan_path),
                    "role": "formosan",
                },
                {
                    "path": str(mandarin_path),
                    "sha256": sha256_file(mandarin_path),
                    "role": "mandarin",
                },
            ]
        else:
            pairs = read_language_pairs(source, formosan_column, mandarin_column)
            file_records = [
                {
                    "path": str(source),
                    "sha256": sha256_file(source),
                    "role": "table",
                }
            ]
        by_upstream[upstream] = len(pairs)
        source_records.append(
            {
                "upstream_lang": upstream,
                "files": file_records,
                "rows": len(pairs),
            }
        )
        for ordinal, (formosan, mandarin) in enumerate(pairs, start=1):
            rows.append(
                {
                    "row_id": f"zheng2024:{upstream}:{ordinal:06d}",
                    "lang_code": our_language_code(upstream),
                    "upstream_lang": upstream,
                    "formosan": formosan,
                    "mandarin": mandarin,
                }
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, dict[str, object]] = {}
    for direction in DIRECTIONS:
        frame = pd.DataFrame(
            [
                {
                    "row_id": row["row_id"],
                    "lang_code": row["lang_code"],
                    "upstream_lang": row["upstream_lang"],
                    "direction": direction,
                    "split": "test",
                    "src": row["formosan"] if direction == F2ZH else row["mandarin"],
                    "ref": row["mandarin"] if direction == F2ZH else row["formosan"],
                    "dialect": "default",
                    "source_corpus": BENCHMARK_SOURCE,
                }
                for row in rows
            ],
            columns=[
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
        path = output_dir / OUTPUT_FILENAMES[direction]
        write_csv_atomic(frame, path)
        outputs[direction] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "rows": len(frame),
        }
    by_language: dict[str, int] = {}
    for upstream, count in by_upstream.items():
        language = our_language_code(upstream)
        by_language[language] = by_language.get(language, 0) + count
    manifest = {
        "schema_version": 1,
        "complete": True,
        "upstream": upstream_record(),
        "conversion": {
            "source_dir": str(source_dir.resolve()),
            "formosan_column": formosan_column,
            "mandarin_column": mandarin_column,
            "languages": selected,
        },
        "source_files": source_records,
        "counts": {
            "total_pairs": len(rows),
            "by_upstream_language": dict(sorted(by_upstream.items())),
            "by_lang_code": dict(sorted(by_language.items())),
        },
        "outputs": outputs,
    }
    write_json(output_dir / MANIFEST_FILENAME, manifest)
    return manifest


def _download_bytes(url: str, destination: Path, timeout: float) -> dict[str, object]:
    request = urllib.request.Request(url, headers={"User-Agent": "formosan-mt-toolkit"})
    temporary = destination.with_name(f".{destination.name}.part")
    temporary.unlink(missing_ok=True)
    digest = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.headers.get_content_type() == "text/html":
                raise SystemExit(
                    f"Expected a release file but received an HTML page: {url}"
                )
            with temporary.open("wb") as handle:
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise SystemExit(
                            f"Download exceeds {MAX_DOWNLOAD_BYTES} bytes: {url}"
                        )
                    digest.update(block)
                    handle.write(block)
        os.replace(temporary, destination)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise SystemExit(f"Cannot download {url}: {exc}") from exc
    return {"url": url, "sha256": digest.hexdigest(), "bytes": size}


def _safe_members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members: list[tarfile.TarInfo] = []
    total = 0
    for member in archive.getmembers():
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise SystemExit(f"Unsafe archive member: {member.name}")
        if member.issym() or member.islnk() or member.isdev():
            raise SystemExit(f"Unsupported archive member type: {member.name}")
        if member.isfile():
            total += member.size
        elif not member.isdir():
            continue
        members.append(member)
    if total > MAX_DOWNLOAD_BYTES:
        raise SystemExit(f"Archive contents exceed {MAX_DOWNLOAD_BYTES} bytes")
    return members


def _extract_archive(archive: Path, staging: Path) -> Path:
    staging.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(staging, members=_safe_members(handle), filter="data")
    entries = sorted(staging.iterdir())
    directories = [entry for entry in entries if entry.is_dir()]
    files = [entry for entry in entries if entry.is_file()]
    if len(directories) == 1 and not files:
        return directories[0]
    return staging


def _fetch_text(url: str, timeout: float) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "formosan-mt-toolkit"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace")
    except OSError as exc:
        raise SystemExit(f"Cannot fetch {url}: {exc}") from exc


def _drive_items(html: str, url: str) -> list[dict[str, str]]:
    marker = "_DRIVE_ivd'] = '"
    start = html.find(marker)
    if start < 0:
        raise SystemExit(f"Google Drive page has no public folder listing: {url}")
    start += len(marker)
    end = html.find("';", start)
    if end < 0:
        raise SystemExit(f"Google Drive page has a malformed folder listing: {url}")
    raw = html[start:end].replace("\\/", "/")
    try:
        payload = json.loads(codecs.decode(raw, "unicode_escape"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot decode Google Drive folder listing {url}: {exc}") from exc
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], list):
        raise SystemExit(f"Google Drive folder listing is empty or malformed: {url}")
    items: list[dict[str, str]] = []
    for item in payload[0]:
        if not isinstance(item, list) or len(item) < 4:
            continue
        items.append(
            {
                "id": str(item[0]),
                "name": str(item[2]),
                "mime": str(item[3]),
            }
        )
    return items


def _single_item(
    items: list[dict[str, str]],
    name: str,
    url: str,
    *,
    folder: bool,
) -> dict[str, str]:
    matches = [
        item
        for item in items
        if item["name"] == name
        and (item["mime"] == DRIVE_FOLDER_MIME) == folder
    ]
    kind = "folder" if folder else "file"
    if len(matches) != 1:
        raise SystemExit(f"Expected one {kind} named {name!r} in {url}, found {len(matches)}")
    return matches[0]


def discover_drive_test_files(
    fetch_text: Callable[[str, float], str],
    timeout: float,
    languages: list[str],
) -> dict[str, dict[str, object]]:
    """Locate each language's aligned test files in the public Drive folder."""
    root_url = f"https://drive.google.com/drive/folders/{UPSTREAM_DRIVE_FOLDER_ID}"
    root_items = _drive_items(fetch_text(root_url, timeout), root_url)
    discovered: dict[str, dict[str, object]] = {}
    for code in languages:
        language_folder = _single_item(root_items, code, root_url, folder=True)
        language_url = f"https://drive.google.com/drive/folders/{language_folder['id']}"
        language_items = _drive_items(fetch_text(language_url, timeout), language_url)
        parallel_folder = _single_item(
            language_items,
            DRIVE_PARALLEL_DATA_FOLDER,
            language_url,
            folder=True,
        )
        parallel_url = f"https://drive.google.com/drive/folders/{parallel_folder['id']}"
        parallel_items = _drive_items(fetch_text(parallel_url, timeout), parallel_url)
        discovered[code] = {
            "folders": {
                "language": language_folder["id"],
                "parallel_data": parallel_folder["id"],
            },
            "files": {
                "formosan": _single_item(
                    parallel_items,
                    f"test.{code}",
                    parallel_url,
                    folder=False,
                ),
                "mandarin": _single_item(
                    parallel_items,
                    DRIVE_MANDARIN_TEST_FILE,
                    parallel_url,
                    folder=False,
                ),
            },
        }
    return discovered


def download_benchmark(
    output_dir: Path,
    *,
    archive_url: str = UPSTREAM_ARCHIVE_URL,
    timeout: float = 60.0,
    languages: list[str] | None = None,
    fetch_text: Callable[[str, float], str] | None = None,
    download_file: Callable[[str, Path, float], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Fetch the pinned archive and the released Drive test files."""
    selected = languages or list(UPSTREAM_LANGUAGES)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / f"formosan-mandarin-{UPSTREAM_COMMIT[:12]}.tar.gz"
    archive_record = _download_bytes(archive_url, archive, timeout)
    repository_dir = output_dir / "repository"
    staging = output_dir / ".repository.incomplete"
    shutil.rmtree(staging, ignore_errors=True)
    extracted = _extract_archive(archive, staging)
    shutil.rmtree(repository_dir, ignore_errors=True)
    os.replace(extracted, repository_dir)
    if extracted != staging and staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    repository_files = [
        {
            "path": path.relative_to(repository_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(repository_dir.rglob("*"))
        if path.is_file()
    ]
    fetch_text = fetch_text or _fetch_text
    download_file = download_file or _download_bytes
    released = discover_drive_test_files(fetch_text, timeout, selected)
    source_dir = output_dir / "source"
    shutil.rmtree(source_dir, ignore_errors=True)
    released_records: dict[str, dict[str, object]] = {}
    data_files: list[str] = []
    for code, record in released.items():
        language_dir = source_dir / code
        language_dir.mkdir(parents=True, exist_ok=True)
        files: dict[str, dict[str, object]] = {}
        for role in ("formosan", "mandarin"):
            item = record["files"][role]
            destination = language_dir / item["name"]
            downloaded = download_file(
                DRIVE_DOWNLOAD_URL.format(file_id=item["id"]),
                destination,
                timeout,
            )
            files[role] = {
                "id": item["id"],
                "name": item["name"],
                "path": str(destination),
                **downloaded,
            }
            data_files.append(destination.relative_to(source_dir).as_posix())
        pairs = read_parallel_lines(
            language_dir / files["formosan"]["name"],
            language_dir / files["mandarin"]["name"],
        )
        released_records[code] = {
            "folders": record["folders"],
            "files": files,
            "rows": len(pairs),
        }
    manifest = {
        "schema_version": 1,
        "complete": True,
        "upstream": upstream_record(),
        "repository": {
            "archive": archive_record,
            "source_dir": str(repository_dir.resolve()),
            "files": repository_files,
        },
        "released": {
            "drive_root_folder_id": UPSTREAM_DRIVE_FOLDER_ID,
            "languages": released_records,
            "data_files": data_files,
        },
        "source_dir": str(source_dir.resolve()),
        "data_files": data_files,
    }
    write_json(output_dir / DOWNLOAD_MANIFEST_FILENAME, manifest)
    return manifest


def _read_benchmark_file(path: Path, direction: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"row_id", "lang_code", "upstream_lang", "direction", "src", "ref"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"{path}: missing benchmark columns: {missing}")
    if frame.empty:
        raise SystemExit(f"{path}: benchmark file is empty")
    if frame["row_id"].duplicated().any():
        raise SystemExit(f"{path}: duplicate row_id values")
    if not frame["direction"].eq(direction).all():
        raise SystemExit(f"{path}: expected only direction={direction}")
    return frame


def _read_train_split(path: Path, target_col: str) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    required = {"lang_code", "formosan_sentence", target_col, "split"}
    missing = sorted(required - set(header))
    if missing:
        raise SystemExit(f"{path}: training split is missing columns: {missing}")
    frame = read_csv_or_columnar(
        path,
        columns=["lang_code", "formosan_sentence", target_col, "split"],
        dtype=str,
        keep_default_na=False,
    )
    frame = frame[frame["split"].str.casefold().eq("train")].reset_index(drop=True)
    if frame.empty:
        raise SystemExit(f"{path}: no training rows found")
    for column in ("lang_code", "formosan_sentence", target_col):
        if not frame[column].str.strip().ne("").all():
            raise SystemExit(f"{path}: empty values in training column {column}")
    return frame


def _text_digest(row_ids: list[str], texts: list[str]) -> str:
    return stable_json_hash(sorted(zip(row_ids, texts, strict=True)))


def _empty_side_counts() -> dict[str, int]:
    record = {"exact_rows": 0}
    for threshold in DIAGNOSTIC_THRESHOLDS:
        record[f"at_{threshold:.2f}_rows"] = 0
    return record


def _empty_counts() -> dict[str, object]:
    record: dict[str, object] = {
        "rows": 0,
        "train_rows": 0,
        "exact_rows": 0,
        "near_duplicate_rows": 0,
        "exposed_rows": 0,
        "unexposed_rows": 0,
        "by_side": {
            side: _empty_side_counts() for side in ("source", "target", "pair")
        },
    }
    for threshold in DIAGNOSTIC_THRESHOLDS:
        record[f"at_{threshold:.2f}_rows"] = 0
    return record


def _add_counts(total: dict[str, object], counts: dict[str, object]) -> None:
    for key, value in total.items():
        if key == "by_side":
            for side, side_counts in value.items():
                for field in side_counts:
                    side_counts[field] += counts["by_side"][side][field]
        else:
            total[key] += counts[key]


def _exposure_counts(
    exposures: list,
    row_ids: list[str],
) -> tuple[dict[str, object], list[str], list[str]]:
    counts = _empty_counts()
    counts["rows"] = len(row_ids)
    exposed_ids: list[str] = []
    unexposed_ids: list[str] = []
    for row_id, exposure in zip(row_ids, exposures, strict=True):
        sides = {
            "source": (bool(exposure.source_exact), exposure.source_exposure),
            "target": (bool(exposure.target_exact), exposure.target_exposure),
            "pair": (bool(exposure.pair_exact), exposure.pair_exposure),
        }
        exact = any(side_exact for side_exact, _ in sides.values())
        scores = [score for _, score in sides.values() if score is not None]
        peak = max(scores) if scores else 0.0
        counts["exact_rows"] += int(exact)
        for threshold in DIAGNOSTIC_THRESHOLDS:
            if peak >= threshold:
                counts[f"at_{threshold:.2f}_rows"] += 1
        for side, (side_exact, side_score) in sides.items():
            side_counts = counts["by_side"][side]
            side_counts["exact_rows"] += int(side_exact)
            for threshold in DIAGNOSTIC_THRESHOLDS:
                if side_score is not None and side_score >= threshold:
                    side_counts[f"at_{threshold:.2f}_rows"] += 1
        if exact or peak >= HIGH_THRESHOLD:
            exposed_ids.append(row_id)
        else:
            unexposed_ids.append(row_id)
    counts["near_duplicate_rows"] = counts["at_0.95_rows"] - counts["exact_rows"]
    counts["exposed_rows"] = len(exposed_ids)
    counts["unexposed_rows"] = len(unexposed_ids)
    return counts, exposed_ids, unexposed_ids


def _audit_direction(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    direction: str,
    scorer: TameScorer,
) -> dict[str, object]:
    reports: dict[str, object] = {}
    totals = _empty_counts()
    exposed_ids: list[str] = []
    unexposed_ids: list[str] = []
    for language, group in frame.groupby("lang_code", sort=True):
        language_train = train[train["lang_code"].eq(language)]
        if language_train.empty:
            raise SystemExit(
                f"Training split has no {language} rows, so {direction} exposure cannot be audited"
            )
        if direction == F2ZH:
            source_column, target_column = "formosan_sentence", "chinese_sentence"
        else:
            source_column, target_column = "chinese_sentence", "formosan_sentence"
        result = scorer.evaluate_corpus(
            train_src=language_train[source_column].tolist(),
            train_tgt=language_train[target_column].tolist(),
            test_src=group["src"].tolist(),
            refs=[group["ref"].tolist()],
            hyp=None,
        )
        counts, exposed, unexposed = _exposure_counts(
            result.exposures,
            group["row_id"].tolist(),
        )
        counts["train_rows"] = len(language_train)
        reports[str(language)] = counts
        exposed_ids.extend(exposed)
        unexposed_ids.extend(unexposed)
        _add_counts(totals, counts)
    return {
        "rows": len(frame),
        "train_rows": len(train),
        "by_language": reports,
        "totals": totals,
        "exposed_row_ids": exposed_ids,
        "unexposed_row_ids": unexposed_ids,
        "source_sha256": _text_digest(frame["row_id"].tolist(), frame["src"].tolist()),
        "reference_sha256": _text_digest(frame["row_id"].tolist(), frame["ref"].tolist()),
        "language_sha256": _text_digest(frame["row_id"].tolist(), frame["lang_code"].tolist()),
    }


def audit_benchmark(
    benchmark_dir: Path,
    train_path: Path,
    output_json: Path,
    *,
    pair_k: int = 50,
    batch_size: int = 8192,
) -> dict[str, object]:
    """Audit benchmark exposure against the train split in both directions."""
    manifest_path = benchmark_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise SystemExit(f"Benchmark manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Malformed benchmark manifest {manifest_path}: {exc}") from exc
    if manifest.get("complete") is not True:
        raise SystemExit(f"Benchmark manifest is incomplete: {manifest_path}")
    if manifest.get("upstream", {}).get("commit") != UPSTREAM_COMMIT:
        raise SystemExit("Benchmark was not converted from the pinned upstream commit")
    target_col = "chinese_sentence"
    train = _read_train_split(train_path, target_col)
    config = build_tame_config(
        high_threshold=HIGH_THRESHOLD,
        pair_k=pair_k,
        batch_size=batch_size,
    )
    scorer = TameScorer(config)
    by_direction: dict[str, object] = {}
    benchmark_files: dict[str, dict[str, object]] = {}
    for direction in DIRECTIONS:
        path = benchmark_dir / OUTPUT_FILENAMES[direction]
        if not path.is_file():
            raise SystemExit(f"Benchmark file is missing: {path}")
        frame = _read_benchmark_file(path, direction)
        benchmark_files[direction] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "rows": len(frame),
        }
        by_direction[direction] = _audit_direction(frame, train, direction, scorer)
    report = {
        "schema_version": 1,
        "complete": True,
        "benchmark": {
            "manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
            },
            "files": benchmark_files,
            "upstream": manifest.get("upstream"),
        },
        "train": {
            "path": str(train_path),
            "sha256": sha256_file(train_path),
            "rows": len(train),
        },
        "configuration": {
            "target_language": "chinese",
            "target_column": target_col,
            "high_threshold": HIGH_THRESHOLD,
            "diagnostic_thresholds": list(DIAGNOSTIC_THRESHOLDS),
            "retrieval": "native_exact",
            "task_conditioning": "lang_code",
            "character_ngram_orders": [3, 4, 5],
            "pair_k": pair_k,
            "batch_size": batch_size,
        },
        "by_direction": by_direction,
    }
    write_json(output_json, report)
    return report


def format_exposure_table(report: dict[str, object], direction: str) -> str:
    direction_report = report["by_direction"][direction]
    lines = [
        (
            f"| Language | Rows | Train rows | Exact | Near >= {HIGH_THRESHOLD:.2f} "
            "| Exposed | Unexposed |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for language, counts in direction_report["by_language"].items():
        lines.append(
            f"| `{language}` | {counts['rows']} | {counts['train_rows']} | "
            f"{counts['exact_rows']} | {counts['near_duplicate_rows']} | "
            f"{counts['exposed_rows']} | {counts['unexposed_rows']} |"
        )
    totals = direction_report["totals"]
    lines.append(
        f"| **Total** | {totals['rows']} | {totals['train_rows']} | "
        f"{totals['exact_rows']} | {totals['near_duplicate_rows']} | "
        f"{totals['exposed_rows']} | {totals['unexposed_rows']} |"
    )
    return "\n".join(lines)


def _read_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"row_id", "lang_code", "direction", "src", "ref"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"{path}: predictions are missing columns: {missing}")
    if frame.empty:
        raise SystemExit(f"{path}: predictions are empty")
    if frame["row_id"].duplicated().any():
        raise SystemExit(f"{path}: duplicate row_id values")
    if frame["direction"].nunique() != 1:
        raise SystemExit(f"{path}: predictions must contain exactly one direction")
    hypothesis_columns = [column for column in ("hyp_default", "hyp") if column in frame.columns]
    if not hypothesis_columns:
        raise SystemExit(f"{path}: predictions need a hyp_default or hyp column")
    return frame


def _score_block(statistics, rows: np.ndarray) -> dict[str, object]:
    return {"samples": int(len(rows)), **statistics.score(rows)}


def score_benchmark(
    predictions_path: Path,
    exposure_path: Path,
    output_json: Path,
) -> dict[str, object]:
    """Score full and unexposed benchmark subsets with chrF++ and BLEU."""
    try:
        exposure = json.loads(exposure_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Malformed exposure report {exposure_path}: {exc}") from exc
    if exposure.get("complete") is not True:
        raise SystemExit(f"Exposure report is incomplete: {exposure_path}")
    predictions = _read_predictions(predictions_path)
    direction = str(predictions["direction"].iloc[0])
    if direction not in DIRECTIONS:
        raise SystemExit(f"Unsupported benchmark direction: {direction}")
    direction_report = exposure.get("by_direction", {}).get(direction)
    if not direction_report:
        raise SystemExit(f"Exposure report has no {direction} results")
    if _text_digest(predictions["row_id"].tolist(), predictions["src"].tolist()) != direction_report["source_sha256"]:
        raise SystemExit("Predictions do not cover the same benchmark sources")
    if (
        _text_digest(predictions["row_id"].tolist(), predictions["ref"].tolist())
        != direction_report["reference_sha256"]
    ):
        raise SystemExit("Predictions do not cover the same benchmark references")
    if (
        _text_digest(predictions["row_id"].tolist(), predictions["lang_code"].tolist())
        != direction_report["language_sha256"]
    ):
        raise SystemExit("Predictions do not use the benchmark language codes")
    hypothesis_column = "hyp_default" if "hyp_default" in predictions.columns else "hyp"
    languages = predictions["lang_code"].astype(str).tolist()
    language_array = np.asarray(languages)
    unexposed_ids = set(direction_report["unexposed_row_ids"])
    unexposed_rows = np.array(
        [index for index, row_id in enumerate(predictions["row_id"]) if row_id in unexposed_ids],
        dtype=int,
    )
    statistics = sentence_statistics(
        predictions[hypothesis_column].tolist(),
        predictions["ref"].tolist(),
        sources=predictions["src"].tolist(),
        bleu_tokenize=bleu_tokenizer_for(direction),
    )
    full_rows = np.arange(len(predictions))
    by_language: dict[str, dict[str, object]] = {}
    for language in sorted(set(languages)):
        language_rows = np.flatnonzero(language_array == language)
        subset_rows = np.intersect1d(language_rows, unexposed_rows)
        by_language[language] = {
            "full": _score_block(statistics, language_rows),
            "unexposed": _score_block(statistics, subset_rows) if len(subset_rows) else None,
        }
    report = {
        "schema_version": 1,
        "complete": True,
        "direction": direction,
        "bleu_tokenize": bleu_tokenizer_for(direction),
        "headline_metric": METRIC_NAMES[0],
        "predictions": {
            "path": str(predictions_path),
            "sha256": sha256_file(predictions_path),
            "rows": len(predictions),
        },
        "exposure": {
            "path": str(exposure_path),
            "sha256": sha256_file(exposure_path),
            "high_threshold": exposure["configuration"]["high_threshold"],
        },
        "full": _score_block(statistics, full_rows),
        "unexposed": _score_block(statistics, unexposed_rows) if len(unexposed_rows) else None,
        "by_language": by_language,
    }
    if report["unexposed"] is None:
        report["warning"] = "Every benchmark row is exposed at the configured threshold."
    write_json(output_json, report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser(
        "download",
        help="Fetch the pinned repository archive and released test files.",
    )
    download.add_argument("--output-dir", type=Path, required=True)
    download.add_argument("--archive-url", default=UPSTREAM_ARCHIVE_URL)
    download.add_argument("--timeout", type=float, default=60.0)
    download.add_argument(
        "--languages",
        help="Comma-separated upstream codes; defaults to every released language.",
    )

    convert = subparsers.add_parser("convert", help="Convert released files to prediction inputs.")
    convert.add_argument("--source-dir", type=Path, required=True)
    convert.add_argument("--output-dir", type=Path, required=True)
    convert.add_argument(
        "--languages",
        help="Comma-separated upstream codes; defaults to every published language.",
    )
    convert.add_argument(
        "--file",
        action="append",
        dest="files",
        metavar="CODE=PATH",
        help="Override the discovered file for one upstream language.",
    )
    convert.add_argument("--formosan-column")
    convert.add_argument("--mandarin-column")

    audit = subparsers.add_parser("audit", help="Audit benchmark exposure against a train split.")
    audit.add_argument("--benchmark-dir", type=Path, required=True)
    audit.add_argument("--train", type=Path, required=True)
    audit.add_argument("--output-json", type=Path, required=True)
    audit.add_argument("--pair-k", type=int, default=50)
    audit.add_argument("--batch-size", type=int, default=8192)

    score = subparsers.add_parser("score", help="Score full and unexposed benchmark subsets.")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--exposure", type=Path, required=True)
    score.add_argument("--output-json", type=Path, required=True)

    args = parser.parse_args()
    if getattr(args, "timeout", 1.0) <= 0:
        parser.error("--timeout must be positive")
    if getattr(args, "pair_k", 1) <= 0:
        parser.error("--pair-k must be positive")
    if getattr(args, "batch_size", 1) <= 0:
        parser.error("--batch-size must be positive")
    return args


def main() -> None:
    args = _parse_args()
    if args.command == "download":
        manifest = download_benchmark(
            args.output_dir,
            archive_url=args.archive_url,
            timeout=args.timeout,
            languages=_parse_language_selection(args.languages),
        )
        print(f"download manifest: {args.output_dir / DOWNLOAD_MANIFEST_FILENAME}")
        print(
            f"repository files: {len(manifest['repository']['files'])}, "
            f"released test files: {len(manifest['data_files'])}"
        )
    elif args.command == "convert":
        manifest = convert_benchmark(
            args.source_dir,
            args.output_dir,
            languages=_parse_language_selection(args.languages),
            overrides=_parse_file_overrides(args.files),
            formosan_column=args.formosan_column,
            mandarin_column=args.mandarin_column,
        )
        print(f"benchmark manifest: {args.output_dir / MANIFEST_FILENAME}")
        print(f"pairs: {manifest['counts']['total_pairs']:,}")
    elif args.command == "audit":
        report = audit_benchmark(
            args.benchmark_dir,
            args.train,
            args.output_json,
            pair_k=args.pair_k,
            batch_size=args.batch_size,
        )
        for direction in DIRECTIONS:
            print(f"\n{direction} exposure")
            print(format_exposure_table(report, direction))
        print(f"\nexposure report: {args.output_json}")
    elif args.command == "score":
        report = score_benchmark(args.predictions, args.exposure, args.output_json)
        print(
            f"full: {report['full']['chrF++']:.2f} chrF++ / "
            f"{report['full']['BLEU']:.2f} BLEU ({report['full']['samples']:,} rows)"
        )
        if report["unexposed"] is None:
            print("unexposed: none, every benchmark row is exposed")
        else:
            print(
                f"unexposed: {report['unexposed']['chrF++']:.2f} chrF++ / "
                f"{report['unexposed']['BLEU']:.2f} BLEU ({report['unexposed']['samples']:,} rows)"
            )
        print(f"score report: {args.output_json}")


if __name__ == "__main__":
    main()
