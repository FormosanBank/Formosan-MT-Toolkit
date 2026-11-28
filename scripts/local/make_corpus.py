#!/usr/bin/env python3
"""Extract provenance-complete pairs using the toolkit MT standard."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from extraction_inventory import (
    load_fetch_inventory,
    load_mt_inventory,
    load_qc_inventory,
)
from mt_standardization import (
    DEFAULT_PROFILE_PATH,
    StandardizationContext,
    StandardizationResult,
    load_profile,
    profile_sha256,
    standardize_text,
)
from pipeline_common import (
    atomic_write_json,
    content_row_id,
    sha256_bytes,
    sha256_file,
    stable_json_hash,
    utc_now,
)
from tqdm import tqdm
from xml_repairs import base_forms

TARGET_MAP: dict[str, set[str]] = {
    "chinese": {"zh", "zho", "chi", "cmn"},
    "english": {"en", "eng"},
}
UNIT_TAGS = {
    "sentences": ("S",),
    "words": ("W",),
    "morphemes": ("M",),
}
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"

MONOLINGUAL_TARGET_CODES = set().union(*TARGET_MAP.values())

OUTPUT_COLUMNS = [
    "row_id",
    "source_record_id",
    "content_sha256",
    "lang_code",
    "formosan_sentence",
    "target_text",
    "source",
    "repository",
    "repository_commit",
    "xml_path",
    "corpus_id",
    "xml_id",
    "qc_final_xml_id",
    "xml_element_index",
    "kindOf",
    "standard_namespace",
    "standard_origin",
    "original_before_qc_sha256",
    "standard_before_qc_sha256",
    "standard_after_qc_sha256",
    "qc_transform_id",
    "qc_revision",
    "dialect",
    "row_type",
    "xml_unit_context",
    "formosan_original",
    "formosan_standard",
    "formosan_original_raw",
    "formosan_source_standard",
    "formosan_mt_standard",
    "source_standard_sha256",
    "mt_standard_sha256",
    "mt_normalization_status",
    "mt_normalization_confidence",
    "mt_eval_eligible",
    "mt_normalization_reason",
    "mt_transformations",
    "mt_unresolved_markers",
    "speaker_label",
    "mt_standard_profile",
    "mt_standard_profile_sha256",
    "target_lang",
    "translation_index",
    "translation_kind",
    "translation_version",
    "contains_unclear",
]
MONOLINGUAL_EXCLUDED_COLUMNS = {
    "target_text",
    "target_lang",
    "translation_index",
    "translation_kind",
    "translation_version",
}
MONOLINGUAL_COLUMNS = [
    column for column in OUTPUT_COLUMNS if column not in MONOLINGUAL_EXCLUDED_COLUMNS
]


@dataclass(frozen=True)
class ExtractedPair:
    row_id: str
    source_record_id: str
    content_sha256: str
    lang_code: str
    formosan_sentence: str
    target_text: str
    source: str
    repository: str
    repository_commit: str
    xml_path: str
    corpus_id: str
    xml_id: str
    qc_final_xml_id: str
    xml_element_index: int
    kind_of: str
    standard_namespace: str
    standard_origin: str
    original_before_qc_sha256: str
    standard_before_qc_sha256: str
    standard_after_qc_sha256: str
    qc_transform_id: str
    qc_revision: str
    dialect: str
    row_type: str
    xml_unit_context: str
    formosan_original: str
    formosan_standard: str
    formosan_original_raw: str
    formosan_source_standard: str
    formosan_mt_standard: str
    source_standard_sha256: str
    mt_standard_sha256: str
    mt_normalization_status: str
    mt_normalization_confidence: str
    mt_eval_eligible: bool
    mt_normalization_reason: str
    mt_transformations: str
    mt_unresolved_markers: str
    speaker_label: str
    mt_standard_profile: str
    mt_standard_profile_sha256: str
    target_lang: str
    translation_index: int
    translation_kind: str
    translation_version: str
    contains_unclear: bool
    variant_of: str = ""

    def to_csv_row(self) -> dict[str, object]:
        row = asdict(self)
        row["kindOf"] = row.pop("kind_of")
        return row


def pair_output_columns(target: str, include_form_variants: bool) -> list[str]:
    """Pair CSV columns; the trace field exists only when variants are on."""
    columns = [column.replace("target_text", target) for column in OUTPUT_COLUMNS]
    return [*columns, "variant_of"] if include_form_variants else columns


def xml_lang(element: ET.Element) -> str:
    return (element.attrib.get(XML_LANG) or element.attrib.get("xml:lang") or "").strip().lower()


def mixed_text(element: ET.Element) -> str:
    return "".join(element.itertext()).strip()


def row_type_for_tag(tag: str) -> str:
    return {"S": "sentence", "W": "lexeme", "M": "morpheme"}[tag]


def xml_unit_context(
    element: ET.Element,
    parents: dict[ET.Element, ET.Element],
) -> str:
    """Classify XML units by structure without relying on source paths."""
    if element.tag == "S":
        return "sentence"

    ancestor_tags: list[str] = []
    parent = parents.get(element)
    while parent is not None:
        ancestor_tags.append(parent.tag)
        parent = parents.get(parent)

    if element.tag == "W":
        if "S" in ancestor_tags:
            return "sentence_word"
        if any(tag in {"W", "M"} for tag in ancestor_tags):
            return "ambiguous_word"
        return "standalone_word"

    if "S" in ancestor_tags:
        return "sentence_morpheme"
    if "W" in ancestor_tags:
        return "word_morpheme"
    if "M" in ancestor_tags:
        return "ambiguous_morpheme"
    return "standalone_morpheme"


def wanted_tags(units: set[str]) -> set[str]:
    return {tag for unit in units for tag in UNIT_TAGS[unit]}


def parse_units(raw: str) -> set[str]:
    units = {part.strip().lower() for part in raw.split(",") if part.strip()}
    unknown = sorted(units - set(UNIT_TAGS))
    if unknown:
        raise SystemExit(f"Unknown --units values: {unknown}. Valid values: {sorted(UNIT_TAGS)}")
    return units or {"sentences", "words"}


def extract_file_targets(
    xml_path: Path,
    *,
    xml_dir: Path,
    provenance: dict[str, str],
    targets: dict[str, set[str]],
    tags: set[str],
    qc_records: dict[tuple[str, str, int, str], dict[str, str]] | None = None,
    mt_records: dict[tuple[str, str, int, str], dict[str, object]] | None = None,
    qc_revision: str = "",
    monolingual_rows: list[dict[str, object]] | None = None,
    include_form_variants: bool = False,
    variant_profile: dict[str, object] | None = None,
    variant_profile_hash: str = "",
) -> tuple[dict[str, list[ExtractedPair]], dict[str, Counter[str]]]:
    stats = {target: Counter() for target in targets}
    tree = ET.parse(xml_path)
    root = tree.getroot()
    source_language = xml_lang(root)
    dialect = (root.get("dialect") or "UNKNOWN").strip() or "UNKNOWN"
    corpus_id = (root.get("id") or "").strip()
    relative = str(xml_path.relative_to(xml_dir))
    source_path = f"{provenance['repository']}/{provenance['source_path']}"
    pairs = {target: [] for target in targets}
    parents = {child: parent for parent in root.iter() for child in parent}

    unit_index = 0
    for element in root.iter():
        if element.tag not in {"S", "W", "M"}:
            continue
        element_index = unit_index
        unit_index += 1
        if element.tag not in tags:
            continue
        for target_stats in stats.values():
            target_stats[f"{element.tag.lower()}_units_seen"] += 1
        unit_context = xml_unit_context(element, parents)
        if unit_context == "sentence_word":
            for target_stats in stats.values():
                target_stats["sentence_nested_word_units_excluded"] += 1
            continue
        final_xml_id = (element.get("id") or "").strip()
        locator = (relative, element.tag, element_index, final_xml_id)
        qc_record = qc_records.get(locator) if qc_records is not None else None
        if qc_records is not None and qc_record is None:
            raise ValueError(f"{relative}:{element.tag}:{final_xml_id} has no QC transform record")
        qc_record = qc_record or {
            "transform_id": "",
            "standard_origin": "unknown",
            "original_before_qc_sha256": "",
            "standard_before_qc_sha256": "",
            "standard_after_qc_sha256": "",
        }
        mt_record = mt_records.get(locator) if mt_records is not None else None
        if mt_records is not None and mt_record is None:
            raise ValueError(f"{relative}:{element.tag}:{final_xml_id} has no MT standard record")
        if mt_record is None:
            raise ValueError("MT standard inventory is required for extraction; run standardize_mt_corpus.py")
        mt_status = str(mt_record.get("mt_normalization_status") or "")
        if mt_status == "ineligible":
            reason = str(mt_record.get("mt_normalization_reason") or "unspecified")
            for target_stats in stats.values():
                target_stats[f"mt_ineligible:{reason}"] += 1
            continue
        standard_text = str(mt_record.get("formosan_mt_standard") or "")
        if not standard_text:
            raise ValueError(f"{relative}:{element.tag}:{final_xml_id} has empty model text with status {mt_status!r}")
        source_standard = str(mt_record.get("formosan_source_standard") or "")
        original_text = str(mt_record.get("formosan_original_raw") or "")
        expected_source_hash = hashlib.sha256(source_standard.encode("utf-8")).hexdigest()
        expected_mt_hash = hashlib.sha256(standard_text.encode("utf-8")).hexdigest()
        if str(mt_record.get("source_standard_sha256") or "") != expected_source_hash:
            raise ValueError(f"{relative}:{element.tag}:{final_xml_id} has a source-standard hash mismatch")
        if str(mt_record.get("mt_standard_sha256") or "") != expected_mt_hash:
            raise ValueError(f"{relative}:{element.tag}:{final_xml_id} has an MT-standard hash mismatch")
        contains_unclear = bool(mt_record.get("contains_unclear_source"))
        source_xml_id = qc_record.get("xml_id") or final_xml_id

        variant_candidates: list[tuple[int, str, StandardizationResult]] = []
        if include_form_variants:
            if variant_profile is None:
                raise ValueError("FORM variant extraction requires the MT standard profile")
            selected_kind = ""
            kinds = {
                (form.get("kindOf") or "").strip().lower()
                for form in base_forms(element)
            }
            if "standard" in kinds:
                selected_kind = "standard"
            elif "original" in kinds:
                selected_kind = "original"
            context = StandardizationContext(
                language=source_language,
                row_type=row_type_for_tag(element.tag),
                repository=provenance["repository"],
                xml_path=provenance["source_path"],
            )
            for position, form in enumerate(element.findall("FORM")):
                if not (form.get("ver") or "").strip():
                    continue
                if (form.get("kindOf") or "").strip().lower() != selected_kind:
                    continue
                raw_variant = mixed_text(form)
                if not raw_variant:
                    for target_stats in stats.values():
                        target_stats["variant_skipped_empty"] += 1
                    continue
                result = standardize_text(
                    raw_variant,
                    context=context,
                    profile=variant_profile,
                    contains_unclear=form.find(".//UNCLEAR") is not None,
                )
                if result.status != "accepted" or not result.text:
                    for target_stats in stats.values():
                        target_stats[f"variant_{result.status}:{result.reason or 'unspecified'}"] += 1
                    continue
                if result.text == standard_text:
                    for target_stats in stats.values():
                        target_stats["variant_skipped_same_as_base"] += 1
                    continue
                variant_candidates.append((position, raw_variant, result))

        target_indices: Counter[str] = Counter()
        for translation in element.findall("TRANSL"):
            target_language = xml_lang(translation)
            matching_targets = [target for target, target_codes in targets.items() if target_language in target_codes]
            if not matching_targets:
                continue
            target_text = mixed_text(translation)
            for target in matching_targets:
                target_index = target_indices[target]
                if not target_text:
                    stats[target]["empty_target"] += 1
                    continue
                row_id = content_row_id(
                    provenance["repository"],
                    provenance["source_path"],
                    element.tag,
                    element_index,
                    source_xml_id,
                    target_language,
                    target_index,
                )
                source_record_id = content_row_id(
                    provenance["repository"],
                    provenance["source_path"],
                    element.tag,
                    element_index,
                    source_xml_id,
                )
                content_hash = sha256_bytes(
                    "\u241f".join(
                        [
                            source_language,
                            standard_text,
                            target_text,
                            target_language,
                            row_type_for_tag(element.tag),
                            unit_context,
                        ]
                    ).encode("utf-8")
                )
                base_pair = ExtractedPair(
                    row_id=row_id,
                    source_record_id=source_record_id,
                    content_sha256=content_hash,
                    lang_code=source_language,
                    formosan_sentence=standard_text,
                    target_text=target_text,
                    source=source_path,
                    repository=provenance["repository"],
                    repository_commit=provenance["repository_commit"],
                    xml_path=provenance["source_path"],
                    corpus_id=corpus_id,
                    xml_id=source_xml_id,
                    qc_final_xml_id=final_xml_id,
                    xml_element_index=element_index,
                    kind_of="standard",
                    standard_namespace="formosan-mt",
                    standard_origin=str(mt_record.get("standard_origin") or "missing"),
                    original_before_qc_sha256=qc_record["original_before_qc_sha256"],
                    standard_before_qc_sha256=qc_record["standard_before_qc_sha256"],
                    standard_after_qc_sha256=qc_record["standard_after_qc_sha256"],
                    qc_transform_id=qc_record["transform_id"],
                    qc_revision=qc_revision,
                    dialect=dialect,
                    row_type=row_type_for_tag(element.tag),
                    xml_unit_context=unit_context,
                    formosan_original=original_text,
                    formosan_standard=source_standard,
                    formosan_original_raw=original_text,
                    formosan_source_standard=source_standard,
                    formosan_mt_standard=standard_text,
                    source_standard_sha256=str(mt_record.get("source_standard_sha256") or ""),
                    mt_standard_sha256=str(mt_record.get("mt_standard_sha256") or ""),
                    mt_normalization_status=mt_status,
                    mt_normalization_confidence=str(mt_record.get("mt_normalization_confidence") or ""),
                    mt_eval_eligible=bool(mt_record.get("mt_eval_eligible")),
                    mt_normalization_reason=str(mt_record.get("mt_normalization_reason") or ""),
                    mt_transformations=str(mt_record.get("mt_transformations") or "[]"),
                    mt_unresolved_markers=str(mt_record.get("mt_unresolved_markers") or ""),
                    speaker_label=str(mt_record.get("speaker_label") or ""),
                    mt_standard_profile=str(mt_record.get("mt_standard_profile") or ""),
                    mt_standard_profile_sha256=str(mt_record.get("mt_standard_profile_sha256") or ""),
                    target_lang=target_language,
                    translation_index=target_index,
                    translation_kind=(translation.get("kindOf") or "").strip(),
                    translation_version=(translation.get("ver") or "").strip(),
                    contains_unclear=contains_unclear,
                )
                pairs[target].append(base_pair)
                for variant_position, raw_variant, result in variant_candidates:
                    variant_text = result.text
                    pairs[target].append(
                        replace(
                            base_pair,
                            row_id=content_row_id(
                                base_pair.row_id,
                                "variant",
                                variant_position,
                            ),
                            content_sha256=sha256_bytes(
                                "\u241f".join(
                                    [
                                        source_language,
                                        variant_text,
                                        target_text,
                                        target_language,
                                        row_type_for_tag(element.tag),
                                        unit_context,
                                        "variant",
                                    ]
                                ).encode("utf-8")
                            ),
                            formosan_sentence=variant_text,
                            standard_origin="form_variant",
                            formosan_original=raw_variant,
                            formosan_standard=raw_variant,
                            formosan_original_raw=raw_variant,
                            formosan_source_standard=raw_variant,
                            formosan_mt_standard=variant_text,
                            source_standard_sha256=hashlib.sha256(
                                raw_variant.encode("utf-8")
                            ).hexdigest(),
                            mt_standard_sha256=hashlib.sha256(
                                variant_text.encode("utf-8")
                            ).hexdigest(),
                            mt_normalization_status=result.status,
                            mt_normalization_confidence=result.confidence,
                            mt_eval_eligible=False,
                            mt_normalization_reason=result.reason,
                            mt_transformations=json.dumps(
                                list(result.transformations)
                            ),
                            mt_unresolved_markers="|".join(
                                result.unresolved_markers
                            ),
                            speaker_label=result.speaker_label,
                            mt_standard_profile=str(
                                (variant_profile or {}).get("profile_id") or ""
                            ),
                            mt_standard_profile_sha256=variant_profile_hash,
                            contains_unclear=False,
                            variant_of=base_pair.row_id,
                        )
                    )
                    stats[target]["variant_pairs"] += 1
                target_indices[target] += 1
                stats[target]["pairs"] += 1

        if monolingual_rows is not None and element.tag == "S":
            has_translation = any(
                xml_lang(translation) in MONOLINGUAL_TARGET_CODES
                and mixed_text(translation)
                for translation in element.findall("TRANSL")
            )
            if not has_translation:
                monolingual_rows.append(
                    {
                        "row_id": content_row_id(
                            provenance["repository"],
                            provenance["source_path"],
                            element.tag,
                            element_index,
                            source_xml_id,
                            "monolingual",
                        ),
                        "source_record_id": content_row_id(
                            provenance["repository"],
                            provenance["source_path"],
                            element.tag,
                            element_index,
                            source_xml_id,
                        ),
                        "content_sha256": sha256_bytes(
                            "\u241f".join(
                                [
                                    source_language,
                                    standard_text,
                                    row_type_for_tag(element.tag),
                                    unit_context,
                                ]
                            ).encode("utf-8")
                        ),
                        "lang_code": source_language,
                        "formosan_sentence": standard_text,
                        "source": source_path,
                        "repository": provenance["repository"],
                        "repository_commit": provenance["repository_commit"],
                        "xml_path": provenance["source_path"],
                        "corpus_id": corpus_id,
                        "xml_id": source_xml_id,
                        "qc_final_xml_id": final_xml_id,
                        "xml_element_index": element_index,
                        "kindOf": "standard",
                        "standard_namespace": "formosan-mt",
                        "standard_origin": str(mt_record.get("standard_origin") or "missing"),
                        "original_before_qc_sha256": qc_record["original_before_qc_sha256"],
                        "standard_before_qc_sha256": qc_record["standard_before_qc_sha256"],
                        "standard_after_qc_sha256": qc_record["standard_after_qc_sha256"],
                        "qc_transform_id": qc_record["transform_id"],
                        "qc_revision": qc_revision,
                        "dialect": dialect,
                        "row_type": row_type_for_tag(element.tag),
                        "xml_unit_context": unit_context,
                        "formosan_original": original_text,
                        "formosan_standard": source_standard,
                        "formosan_original_raw": original_text,
                        "formosan_source_standard": source_standard,
                        "formosan_mt_standard": standard_text,
                        "source_standard_sha256": str(mt_record.get("source_standard_sha256") or ""),
                        "mt_standard_sha256": str(mt_record.get("mt_standard_sha256") or ""),
                        "mt_normalization_status": mt_status,
                        "mt_normalization_confidence": str(mt_record.get("mt_normalization_confidence") or ""),
                        "mt_eval_eligible": bool(mt_record.get("mt_eval_eligible")),
                        "mt_normalization_reason": str(mt_record.get("mt_normalization_reason") or ""),
                        "mt_transformations": str(mt_record.get("mt_transformations") or "[]"),
                        "mt_unresolved_markers": str(mt_record.get("mt_unresolved_markers") or ""),
                        "speaker_label": str(mt_record.get("speaker_label") or ""),
                        "mt_standard_profile": str(mt_record.get("mt_standard_profile") or ""),
                        "mt_standard_profile_sha256": str(mt_record.get("mt_standard_profile_sha256") or ""),
                        "contains_unclear": contains_unclear,
                    }
                )
                for target_stats in stats.values():
                    target_stats["monolingual_sentences"] += 1
    return pairs, stats


def extract_file(
    xml_path: Path,
    *,
    xml_dir: Path,
    provenance: dict[str, str],
    target_codes: set[str],
    tags: set[str],
    qc_records: dict[tuple[str, str, int, str], dict[str, str]] | None = None,
    mt_records: dict[tuple[str, str, int, str], dict[str, object]] | None = None,
    qc_revision: str = "",
    monolingual_rows: list[dict[str, object]] | None = None,
    include_form_variants: bool = False,
    variant_profile: dict[str, object] | None = None,
    variant_profile_hash: str = "",
) -> tuple[list[ExtractedPair], Counter[str]]:
    pairs, stats = extract_file_targets(
        xml_path,
        xml_dir=xml_dir,
        provenance=provenance,
        targets={"target": target_codes},
        tags=tags,
        qc_records=qc_records,
        mt_records=mt_records,
        qc_revision=qc_revision,
        monolingual_rows=monolingual_rows,
        include_form_variants=include_form_variants,
        variant_profile=variant_profile,
        variant_profile_hash=variant_profile_hash,
    )
    return pairs["target"], stats["target"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract parallel rows using the toolkit MT standard.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--xml-dir", default="downloaded_xml", type=Path)
    parser.add_argument("--target", choices=TARGET_MAP.keys())
    parser.add_argument("--out", default="corpus.csv", type=Path)
    parser.add_argument(
        "--output",
        action="append",
        default=[],
        metavar="TARGET=PATH",
        help="Extract multiple targets in one traversal; repeat for each output.",
    )
    parser.add_argument(
        "--units",
        default="sentences,words",
        help="Comma-separated XML units: sentences, words, morphemes.",
    )
    parser.add_argument(
        "--monolingual-out",
        type=Path,
        help=(
            "Write standard-tier Formosan sentences with no Chinese or English "
            "translation. The file is unfiltered until a post-split export."
        ),
    )
    parser.add_argument(
        "--include-form-variants",
        action="store_true",
        help=(
            "Emit train-only rows for ver=alt FORM variants of the selected "
            "standard or original tier."
        ),
    )
    args = parser.parse_args()
    if bool(args.target) == bool(args.output):
        raise SystemExit("Choose either --target with --out or one or more --output TARGET=PATH values")
    return args


def target_outputs(args: argparse.Namespace) -> dict[str, Path]:
    if args.target:
        return {args.target: args.out}
    outputs: dict[str, Path] = {}
    for value in args.output:
        target, separator, raw_path = value.partition("=")
        target = target.strip().lower()
        if not separator or target not in TARGET_MAP or not raw_path.strip():
            raise SystemExit(f"Invalid --output {value!r}; expected one of {sorted(TARGET_MAP)} followed by =PATH")
        if target in outputs:
            raise SystemExit(f"Duplicate --output target: {target}")
        outputs[target] = Path(raw_path).expanduser()
    return outputs


def main() -> None:
    args = parse_args()
    outputs = target_outputs(args)
    xml_dir = args.xml_dir.expanduser().resolve()
    xml_files = sorted(xml_dir.rglob("*.xml"))
    if not xml_files:
        raise SystemExit(f"No XML files found under {xml_dir}")

    fetch_inventory = load_fetch_inventory(xml_dir)
    qc_inventory, qc_manifest = load_qc_inventory(xml_dir)
    mt_inventory, mt_manifest = load_mt_inventory(xml_dir)
    actual_xml = {str(path.relative_to(xml_dir)) for path in xml_files}
    expected_xml = set(fetch_inventory)
    missing_xml = sorted(expected_xml - actual_xml)
    unexpected_xml = sorted(actual_xml - expected_xml)
    if missing_xml or unexpected_xml:
        raise SystemExit(
            "Downloaded XML does not match the immutable fetch inventory: "
            f"missing={missing_xml[:10]}, unexpected={unexpected_xml[:10]}"
        )
    qc_revision = str(qc_manifest["formosanbank_qc"]["revision"])
    variant_profile: dict[str, object] | None = None
    variant_profile_hash = ""
    if args.include_form_variants:
        profile_record = mt_manifest.get("profile", {})
        profile_path = Path(str(profile_record.get("path") or DEFAULT_PROFILE_PATH))
        variant_profile = load_profile(profile_path)
        variant_profile_hash = profile_sha256(profile_path)
        if variant_profile_hash != str(profile_record.get("sha256") or ""):
            raise SystemExit(
                "FORM variant extraction profile does not match the MT standard manifest"
            )
    targets = {target: TARGET_MAP[target] for target in outputs}
    tags = wanted_tags(parse_units(args.units))
    all_stats = {target: Counter() for target in outputs}
    file_reports = {target: [] for target in outputs}
    errors: list[str] = []
    temporary_outputs = {target: output.with_name(f".{output.name}.extracting") for target, output in outputs.items()}
    monolingual_output = args.monolingual_out.expanduser() if args.monolingual_out else None
    temporary_monolingual = (
        monolingual_output.with_name(f".{monolingual_output.name}.extracting")
        if monolingual_output
        else None
    )
    handles = {}
    writers = {}
    monolingual_handle = None
    monolingual_writer = None
    monolingual_counts: Counter[str] = Counter()
    monolingual_files: list[dict[str, object]] = []
    row_counts = Counter()
    source_languages: dict[str, str] = {}
    committed = False
    try:
        for target, output in outputs.items():
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = temporary_outputs[target]
            temporary.unlink(missing_ok=True)
            handle = temporary.open("w", newline="", encoding="utf-8")
            handles[target] = handle
            output_columns = pair_output_columns(
                target,
                args.include_form_variants,
            )
            writer = csv.DictWriter(
                handle,
                fieldnames=output_columns,
                restval="",
                extrasaction="ignore",
            )
            writer.writeheader()
            writers[target] = writer
        if monolingual_output is not None and temporary_monolingual is not None:
            monolingual_output.parent.mkdir(parents=True, exist_ok=True)
            temporary_monolingual.unlink(missing_ok=True)
            monolingual_handle = temporary_monolingual.open("w", newline="", encoding="utf-8")
            monolingual_writer = csv.DictWriter(
                monolingual_handle,
                fieldnames=MONOLINGUAL_COLUMNS,
                restval="",
            )
            monolingual_writer.writeheader()

        for xml_path in tqdm(xml_files, desc="Extract XML", unit="file"):
            relative = str(xml_path.relative_to(xml_dir))
            provenance = fetch_inventory.get(relative)
            if provenance is None:
                errors.append(f"{relative}: no kept record in fetch inventory")
                continue
            file_monolingual: list[dict[str, object]] = []
            try:
                pairs, stats = extract_file_targets(
                    xml_path,
                    xml_dir=xml_dir,
                    provenance=provenance,
                    targets=targets,
                    tags=tags,
                    qc_records=qc_inventory,
                    mt_records=mt_inventory,
                    qc_revision=qc_revision,
                    monolingual_rows=file_monolingual if monolingual_writer else None,
                    include_form_variants=args.include_form_variants,
                    variant_profile=variant_profile,
                    variant_profile_hash=variant_profile_hash,
                )
            except (ET.ParseError, ValueError) as exc:
                errors.append(f"{relative}: {exc}")
                continue
            post_qc_hash = sha256_file(xml_path)
            if monolingual_writer is not None:
                for row in file_monolingual:
                    monolingual_writer.writerow(row)
                    monolingual_counts[str(row["lang_code"])] += 1
                monolingual_files.append(
                    {
                        "path": relative,
                        "post_qc_sha256": post_qc_hash,
                        "monolingual_sentences": len(file_monolingual),
                    }
                )
            for target in outputs:
                for pair in pairs[target]:
                    row = pair.to_csv_row()
                    row[target] = row.pop("target_text")
                    writers[target].writerow(row)
                    row_counts[target] += 1
                    source_languages.setdefault(target, pair.lang_code)
                all_stats[target].update(stats[target])
                all_stats[target]["files_parsed"] += 1
                all_stats[target]["files_with_pairs" if pairs[target] else "files_without_pairs"] += 1
                file_reports[target].append(
                    {
                        "path": relative,
                        "post_qc_sha256": post_qc_hash,
                        "pairs": len(pairs[target]),
                        **dict(stats[target]),
                    }
                )

        for handle in handles.values():
            handle.close()
        handles.clear()
        if monolingual_handle is not None:
            monolingual_handle.close()
            monolingual_handle = None

        if errors:
            preview = "\n".join(f"  - {error}" for error in errors[:25])
            suffix = f"\n  ... and {len(errors) - 25} more" if len(errors) > 25 else ""
            raise SystemExit(f"Extraction failed:\n{preview}{suffix}")
        empty_targets = [target for target in outputs if not row_counts[target]]
        if empty_targets:
            raise SystemExit(f"No translation pairs found for {', '.join(empty_targets)} under {xml_dir}")
        for target, output in outputs.items():
            os.replace(temporary_outputs[target], output)
        if monolingual_output is not None and temporary_monolingual is not None:
            os.replace(temporary_monolingual, monolingual_output)
        committed = True
    finally:
        for handle in handles.values():
            handle.close()
        if monolingual_handle is not None:
            monolingual_handle.close()
        if not committed:
            for temporary in temporary_outputs.values():
                temporary.unlink(missing_ok=True)
            if temporary_monolingual is not None:
                temporary_monolingual.unlink(missing_ok=True)

    shared_report = {
        "schema_version": 3,
        "created_at": utc_now(),
        "xml_dir": str(xml_dir),
        "fetch_inventory_sha256": sha256_file(xml_dir / "_fetch_inventory.jsonl"),
        "qc_manifest_sha256": sha256_file(xml_dir / "_qc_manifest.json"),
        "qc_transform_inventory_sha256": qc_manifest["transform_inventory"]["sha256"],
        "mt_standard_manifest_sha256": sha256_file(xml_dir / "_mt_standard_manifest.json"),
        "mt_standard_inventory_sha256": mt_manifest["inventory"]["sha256"],
        "mt_standard_profile": mt_manifest["profile"],
        "qc_revision": qc_revision,
        "units": sorted(parse_units(args.units)),
        "files_total": len(xml_files),
        "complete": True,
    }
    for target, output in outputs.items():
        report = {
            **shared_report,
            "output": str(output),
            "source_language": source_languages[target],
            "target": target,
            "target_codes": sorted(targets[target]),
            "rows": row_counts[target],
            "counts": dict(sorted(all_stats[target].items())),
            "file_inventory_sha256": stable_json_hash(file_reports[target]),
        }
        report_path = output.with_suffix(".extraction.json")
        atomic_write_json(report_path, report)
        print(f"Wrote {row_counts[target]:,} MT-standard pairs -> {output}")
        print(f"Extraction report: {report_path}")
    if monolingual_output is not None:
        report = {
            **shared_report,
            "output": str(monolingual_output),
            "source_languages": dict(sorted(monolingual_counts.items())),
            "rows": sum(monolingual_counts.values()),
            "counts": {"monolingual_sentences": sum(monolingual_counts.values())},
            "file_inventory_sha256": stable_json_hash(monolingual_files),
            "eval_exclusion_applied": False,
        }
        report_path = monolingual_output.with_suffix(".extraction.json")
        atomic_write_json(report_path, report)
        print(f"Wrote {report['rows']:,} unfiltered monolingual sentences -> {monolingual_output}")
        print(f"Monolingual extraction report: {report_path}")


if __name__ == "__main__":
    main()
