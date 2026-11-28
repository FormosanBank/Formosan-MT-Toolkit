#!/usr/bin/env python3
"""Count glottal-stop apostrophe variants in public standard FORMs.

Reports, per text language, how often each apostrophe code point occurs in the
standard tier under a Corpora checkout that follows the public release layout
(Corpora/<repository>/XML/...). The standard tier is the supplied
kindOf="standard" FORM, or the original or untyped FORM when a unit has no
nonempty standard, matching the corpus build. Examples are the tokens that
contain the character.
"""

from __future__ import annotations

import argparse
import collections
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

from xml_repairs import base_forms

XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
UNIT_TAGS = frozenset({"S", "W", "M"})
CHARACTERS = ("'", "’", "ʼ", "‘", "`", "´")
NAMES = {
    "'": "U+0027 APOSTROPHE",
    "’": "U+2019 RIGHT SINGLE QUOTATION MARK",
    "ʼ": "U+02BC MODIFIER LETTER APOSTROPHE",
    "‘": "U+2018 LEFT SINGLE QUOTATION MARK",
    "`": "U+0060 GRAVE ACCENT",
    "´": "U+00B4 ACUTE ACCENT",
}


def _kind(form: ET.Element) -> str:
    return (form.get("kindOf") or "").strip().lower()


def _text(form: ET.Element | None) -> str:
    return "" if form is None else "".join(form.itertext()).strip()


def standard_form_text(element: ET.Element) -> str:
    forms = base_forms(element)
    standard = next((form for form in forms if _kind(form) == "standard"), None)
    original = next((form for form in forms if _kind(form) == "original"), None)
    untyped = next((form for form in forms if not _kind(form)), None)
    for form in (standard, original, untyped):
        value = _text(form)
        if value:
            return value
    return ""


def standard_forms(corpora: Path) -> Iterator[tuple[str, str]]:
    for path in sorted(corpora.rglob("*.xml")):
        relative = path.relative_to(corpora)
        if "XML" not in relative.parts:
            continue
        try:
            tree = ET.parse(path)
        except ET.ParseError as exc:
            print(f"skipped malformed XML {relative}: {exc}")
            continue
        for text in tree.iter("TEXT"):
            language = (text.get(XML_LANG) or "").strip()
            if not language:
                continue
            for element in text.iter():
                if element.tag not in UNIT_TAGS:
                    continue
                value = standard_form_text(element)
                if value:
                    yield language, value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count apostrophe variants in standard FORMs of a Corpora checkout.",
    )
    parser.add_argument("corpora", type=Path)
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args()

    counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    forms: collections.Counter[str] = collections.Counter()
    examples: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for language, value in standard_forms(args.corpora.expanduser().resolve()):
        forms[language] += 1
        tokens = value.split()
        for character in CHARACTERS:
            occurrences = value.count(character)
            if not occurrences:
                continue
            counts[language][character] += occurrences
            if len(examples[(language, character)]) < args.examples:
                token = next(token for token in tokens if character in token)
                if token not in examples[(language, character)]:
                    examples[(language, character)].append(token)

    print(f"{'lang':6} {'forms':>9} " + " ".join(f"{name.split()[0]:>8}" for name in NAMES.values()))
    for language in sorted(forms):
        row = [counts[language][character] for character in CHARACTERS]
        print(f"{language:6} {forms[language]:9d} " + " ".join(f"{count:8d}" for count in row))
    print()
    for character in CHARACTERS:
        total = sum(counts[language][character] for language in counts)
        print(f"{NAMES[character]}: {total}")
        for language in sorted(counts):
            tokens = examples[(language, character)]
            if tokens:
                print(f"  {language}: {json.dumps(tokens, ensure_ascii=False)}")


if __name__ == "__main__":
    main()