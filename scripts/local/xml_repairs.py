"""Deterministic FormosanBank XML repairs for MT corpus preparation."""

from __future__ import annotations

import hashlib
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

PROVENANCE_ATTR = "_mt_toolkit_transform_id"
ZERO_WIDTH_CHARACTERS = frozenset("\u200b\u200c\u200d\ufeff")
UNIT_TAGS = frozenset({"S", "W", "M"})
QUARANTINE_DETAIL_LIMIT = 200


def _direct_content(
    element: ET.Element,
) -> list[tuple[ET.Element | None, str]]:
    content: list[tuple[ET.Element | None, str]] = []
    if element.text and element.text.strip():
        content.append((None, element.text))
    for child in element:
        if child.tail and child.tail.strip():
            content.append((child, child.tail))
    return content


def _punctuation_only(text: str) -> bool:
    return all(
        character.isspace()
        or unicodedata.category(character)[0] in {"P", "S"}
        for character in text
    )


def _remove_zero_width_characters(
    *,
    element: ET.Element,
    relative: str,
    repairs: list[dict[str, object]],
) -> int:
    repaired = 0
    for field in [
        *element.findall("FORM"),
        *element.findall("TRANSL"),
    ]:
        if not field.text or not any(
            character in field.text
            for character in ZERO_WIDTH_CHARACTERS
        ):
            continue
        before = field.text
        field.text = "".join(
            character
            for character in before
            if character not in ZERO_WIDTH_CHARACTERS
        )
        repairs.append(
            {
                "repair": "remove_zero_width_characters",
                "xml_path": relative,
                "element_tag": element.tag,
                "xml_id": element.get("id", ""),
                "field_tag": field.tag,
                "field_kind": field.get("kindOf", ""),
                "before_sha256": hashlib.sha256(
                    before.encode("utf-8")
                ).hexdigest(),
                "after_sha256": hashlib.sha256(
                    field.text.encode("utf-8")
                ).hexdigest(),
            }
        )
        repaired += 1
    return repaired


def _trim_form_boundaries(
    *,
    element: ET.Element,
    relative: str,
    repairs: list[dict[str, object]],
) -> int:
    repaired = 0
    for form in element.findall("FORM"):
        if len(form) or not form.text:
            continue
        trimmed = form.text.strip()
        if trimmed == form.text:
            continue
        repairs.append(
            {
                "repair": "trim_form_boundary_whitespace",
                "xml_path": relative,
                "element_tag": element.tag,
                "xml_id": element.get("id", ""),
                "form_kind": form.get("kindOf", ""),
                "before_sha256": hashlib.sha256(
                    form.text.encode("utf-8")
                ).hexdigest(),
                "after_sha256": hashlib.sha256(
                    trimmed.encode("utf-8")
                ).hexdigest(),
            }
        )
        form.text = trimmed
        repaired += 1
    return repaired


def base_forms(element: ET.Element) -> list[ET.Element]:
    """FORM children that are not marked as a ``ver`` variant."""
    return [
        form
        for form in element.findall("FORM")
        if not (form.get("ver") or "").strip()
    ]


def _standard_form(element: ET.Element) -> ET.Element | None:
    return next(
        (
            form
            for form in base_forms(element)
            if (form.get("kindOf") or "").strip().lower() == "standard"
        ),
        None,
    )


def _form_tier_defect(element: ET.Element) -> str | None:
    """Name the reason a unit's source tier cannot be chosen, if there is one."""
    forms = base_forms(element)
    kinds = Counter(
        (form.get("kindOf") or "").strip().lower() for form in forms
    )
    if kinds["original"] > 1 or kinds["standard"] > 1:
        return "duplicate_form_tier"
    if kinds["original"] or kinds["standard"]:
        return "duplicate_form_tier" if kinds[""] > 1 else None
    if forms and kinds[""] != 1:
        return "no_original_form"
    return None


def _quarantine_unit(
    root: ET.Element,
    element: ET.Element,
    *,
    reason: str,
    detail: str,
    relative: str,
    repairs: list[dict[str, object]],
    dispositions: dict[str, str],
) -> set[ET.Element]:
    """Remove one unit with its nested units and record why.

    Text after the unit belongs to its parent, so it is kept there for the
    parent's own content check.
    """
    parent = next(node for node in root.iter() if element in list(node))
    position = list(parent).index(element)
    if element.tail:
        if position:
            previous = parent[position - 1]
            previous.tail = (previous.tail or "") + element.tail
        else:
            parent.text = (parent.text or "") + element.tail
    parent.remove(element)

    removed = {unit for unit in element.iter() if unit.tag in UNIT_TAGS}
    for unit in removed:
        token = unit.get(PROVENANCE_ATTR, "")
        if token:
            dispositions[token] = f"quarantined_{reason}"
    repairs.append(
        {
            "repair": f"quarantine_{reason}",
            "xml_path": relative,
            "element_tag": element.tag,
            "xml_id": element.get("id", ""),
            "transform_id": element.get(PROVENANCE_ATTR, ""),
            "units_removed": len(removed),
            "content": detail[:QUARANTINE_DETAIL_LIMIT],
        }
    )
    return removed


def quarantine_ambiguous_forms(
    corpus_dir: Path,
) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Remove units whose source FORM tier cannot be identified."""
    repairs: list[dict[str, object]] = []
    dispositions: dict[str, str] = {}
    for xml_file in sorted(corpus_dir.rglob("*.xml")):
        tree = ET.parse(xml_file)
        root = tree.getroot()
        relative = str(xml_file.relative_to(corpus_dir))
        removed: set[ET.Element] = set()
        for element in list(root.iter()):
            if element.tag not in UNIT_TAGS or element in removed:
                continue
            reason = _form_tier_defect(element)
            if reason is None:
                continue
            detail = " | ".join(
                f"{form.get('kindOf') or 'untyped'}: "
                f"{''.join(form.itertext()).strip()}"
                for form in base_forms(element)
            )
            removed |= _quarantine_unit(
                root,
                element,
                reason=reason,
                detail=detail,
                relative=relative,
                repairs=repairs,
                dispositions=dispositions,
            )
        if removed:
            tree.write(xml_file, encoding="utf-8", xml_declaration=True)
    return repairs, dispositions


def repair_mt_xml_structure(
    corpus_dir: Path,
) -> tuple[dict[str, int], list[dict[str, object]], dict[str, str]]:
    """Repair deterministic field defects and quarantine unrepairable units."""
    stats: Counter[str] = Counter()
    repairs: list[dict[str, object]] = []
    removal_dispositions: dict[str, str] = {}

    for xml_file in sorted(corpus_dir.rglob("*.xml")):
        tree = ET.parse(xml_file)
        root = tree.getroot()
        relative = str(xml_file.relative_to(corpus_dir))
        changed = False
        removed: set[ET.Element] = set()
        seen_ids: set[str] = set()
        duplicate_counts: Counter[str] = Counter()
        referenced_ids = {
            value.lstrip("#")
            for element in root.iter()
            for name, value in element.attrib.items()
            if name != "id" and value
        }

        for element in list(root.iter()):
            if element.tag not in UNIT_TAGS or element in removed:
                continue
            untyped_content = [
                text.strip()
                for _, text in _direct_content(element)
                if not _punctuation_only(text)
            ]
            if untyped_content:
                removed |= _quarantine_unit(
                    root,
                    element,
                    reason="untyped_content",
                    detail=" | ".join(untyped_content),
                    relative=relative,
                    repairs=repairs,
                    dispositions=removal_dispositions,
                )
                stats["untyped_content_units_quarantined"] += 1
                changed = True
                continue
            if element.tag == "S" and any(
                "∅" in "".join(form.itertext())
                for form in element.findall("FORM")
                if (form.get("kindOf") or "").strip().lower()
                == "standard"
            ):
                stats["null_source_sentences_preserved"] += 1

            if any(
                "*" in "".join(form.itertext())
                for form in element.findall("FORM")
                if (form.get("kindOf") or "").strip().lower()
                in {"original", "standard"}
            ):
                stats["source_annotation_units_preserved"] += 1

            zero_width = _remove_zero_width_characters(
                element=element,
                relative=relative,
                repairs=repairs,
            )
            if zero_width:
                stats["zero_width_fields_repaired"] += zero_width
                changed = True

            boundary_repairs = _trim_form_boundaries(
                element=element,
                relative=relative,
                repairs=repairs,
            )
            if boundary_repairs:
                stats[
                    "form_boundary_whitespace_trimmed"
                ] += boundary_repairs
                changed = True

            standard = _standard_form(element)
            standard_text = (
                "".join(standard.itertext()).strip()
                if standard is not None
                else ""
            )
            if standard is not None and not standard_text:
                if element.tag == "S":
                    if standard.find("UNCLEAR") is not None:
                        stats["unclear_source_sentences_preserved"] += 1
                    elif element.findall("AUDIO"):
                        stats[
                            "untranscribed_audio_sentences_preserved"
                        ] += 1
                    else:
                        stats[
                            "empty_source_sentences_preserved"
                        ] += 1
                else:
                    stats["empty_source_lexical_units_preserved"] += 1
            elif (
                standard is None
                and element.tag == "S"
                and element.findall("AUDIO")
            ):
                stats["untranscribed_audio_sentences_preserved"] += 1

            for owner, text in _direct_content(element):
                if owner is None:
                    element.text = None
                else:
                    owner.tail = None
                repairs.append(
                    {
                        "repair": "remove_untyped_punctuation",
                        "xml_path": relative,
                        "element_tag": element.tag,
                        "xml_id": element.get("id", ""),
                        "content": text.strip(),
                    }
                )
                stats["untyped_punctuation_removed"] += 1
                changed = True

            xml_id = (element.get("id") or "").strip()
            if not xml_id:
                continue
            duplicate_counts[xml_id] += 1
            if xml_id not in seen_ids:
                seen_ids.add(xml_id)
                continue
            if xml_id in referenced_ids:
                raise SystemExit(
                    f"Cannot disambiguate referenced duplicate id "
                    f"{xml_id!r} in {relative}"
                )
            suffix = duplicate_counts[xml_id]
            candidate = f"{xml_id}__mtdup{suffix}"
            while candidate in seen_ids:
                suffix += 1
                candidate = f"{xml_id}__mtdup{suffix}"
            element.set("id", candidate)
            seen_ids.add(candidate)
            repairs.append(
                {
                    "repair": "disambiguate_duplicate_id",
                    "xml_path": relative,
                    "element_tag": element.tag,
                    "source_xml_id": xml_id,
                    "final_xml_id": candidate,
                    "transform_id": element.get(PROVENANCE_ATTR, ""),
                }
            )
            stats["duplicate_ids_disambiguated"] += 1
            changed = True

        if changed:
            tree.write(xml_file, encoding="utf-8", xml_declaration=True)

    return dict(stats), repairs, removal_dispositions
