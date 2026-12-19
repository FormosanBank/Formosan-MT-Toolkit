#!/usr/bin/env python3
"""Apply the corpus MT standardization profile to Formosan inference input."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# absolute(), not resolve(): the Hugging Face cache links each file to a blob
# elsewhere, and the packaged profile sits next to the link.
SCRIPT_DIR = Path(__file__).absolute().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
LOCAL_SCRIPTS = PROJECT_ROOT / "scripts" / "local"
if LOCAL_SCRIPTS.is_dir():
    sys.path.insert(0, str(LOCAL_SCRIPTS))

from mt_standardization import (  # noqa: E402
    StandardizationContext,
    assert_idempotent,
    load_profile,
    standardize_text,
)

PACKAGED_PROFILE = SCRIPT_DIR / "mt_standardization_profile.json"
PROJECT_PROFILE = PROJECT_ROOT / "config" / "mt_standardization.json"


def default_profile_path() -> Path:
    if PACKAGED_PROFILE.is_file():
        return PACKAGED_PROFILE
    return PROJECT_PROFILE


def normalize_formosan(
    text: str,
    lang_code: str,
    *,
    row_type: str = "sentence",
    source_repository: str = "inference",
    source_path: str = "interactive",
    profile_path: Path | None = None,
) -> str:
    """Return model-ready Formosan text or reject unresolved notation."""
    path = (profile_path or default_profile_path()).expanduser().resolve()
    profile = load_profile(path)
    context = StandardizationContext(
        language=lang_code.strip().lower(),
        row_type=row_type,
        repository=source_repository,
        xml_path=source_path,
    )
    result = standardize_text(text, context=context, profile=profile)
    if result.status != "accepted":
        raise ValueError(
            "Formosan input is not safe to normalize automatically: "
            f"{result.reason or result.status}"
        )
    assert_idempotent(result, context=context, profile=profile)
    return result.text


# CJK ideographs plus CJK and full-width punctuation, including the ellipsis and dash.
_CJK = "\u2014\u2026\u2e80-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef"
_CJK_CHAR = re.compile(f"[{_CJK}]")
_MARKS = {",": "，", "?": "？", "!": "！", ":": "：", ";": "；", "(": "（", ")": "）", "...": "…"}
_ELLIPSIS = r"(?<!\.)\.\.\.(?!\.)"
_MARK = rf"(?:{_ELLIPSIS}|[,?!:;()])"
_MARK_RUN = re.compile(rf"\s*{_MARK}(?:\s*{_MARK})*\s*")
_PAIRED_PARENS = re.compile(r"\s*\(([^()]*)\)\s*")
_PAIRED_QUOTES = re.compile(r'\s*"([^"]*)"\s*')


def _is_cjk(char: str) -> bool:
    return bool(char) and _CJK_CHAR.match(char) is not None


def _neighbors_cjk(text: str, match: re.Match[str]) -> tuple[bool, bool]:
    """Say whether the text before and after a match is CJK, ignoring spaces."""
    return (
        _is_cjk(text[: match.start()].rstrip()[-1:]),
        _is_cjk(text[match.end() :].lstrip()[:1]),
    )


def _with_outer_spaces(match: re.Match[str], body: str, left: bool, right: bool) -> str:
    """Put ``body`` where ``match`` was, dropping spaces that touch CJK text."""
    run = match.group(0)
    lead = run[: len(run) - len(run.lstrip())]
    trail = run[len(run.rstrip()) :]
    return ("" if left else lead) + body + ("" if right else trail)


def _replace_pairs(text: str, pattern: re.Pattern[str], open_mark: str, close_mark: str) -> str:
    """Convert matched pairs that hold CJK text or sit next to it."""

    def convert(match: re.Match[str]) -> str:
        left, right = _neighbors_cjk(text, match)
        inner = match.group(1)
        if not (left or right or _CJK_CHAR.search(inner)):
            return match.group(0)
        return _with_outer_spaces(match, f"{open_mark}{inner.strip()}{close_mark}", left, right)

    return pattern.sub(convert, text)


def _replace_runs(text: str) -> str:
    """Convert runs of marks that sit next to CJK text."""

    def convert(match: re.Match[str]) -> str:
        left, right = _neighbors_cjk(text, match)
        if not (left or right):
            return match.group(0)
        marks = "".join(_MARKS[mark] for mark in re.findall(_MARK, match.group(0)))
        return _with_outer_spaces(match, marks, left, right)

    return _MARK_RUN.sub(convert, text)


def restore_chinese_punctuation(text: str) -> str:
    """Return Chinese model output with full-width punctuation restored.

    NLLB's SentencePiece normalizer turns full-width punctuation into ASCII, so
    a Chinese model can only emit `, ? ! : ; ( ) ...` and `"`. This maps them to
    `，？！：；（）…` and `＂` when a mark touches CJK text, ignoring spaces, and
    removes the spaces the decoder leaves between a mark and CJK text.
    Parentheses and quotes convert as pairs when the pair holds CJK text or
    sits next to it. Marks between digits (`1,000`) or between Latin words are
    unchanged. Each pass only turns ASCII marks into full-width ones, so the
    loop ends and a second call changes nothing.
    """
    while True:
        restored = _replace_pairs(text, _PAIRED_PARENS, "（", "）")
        restored = _replace_pairs(restored, _PAIRED_QUOTES, "＂", "＂")
        restored = _replace_runs(restored)
        if restored == text:
            return text
        text = restored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--lang-code", required=True)
    parser.add_argument("--row-type", default="sentence")
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    print(
        normalize_formosan(
            args.text,
            args.lang_code,
            row_type=args.row_type,
            profile_path=args.profile,
        )
    )


if __name__ == "__main__":
    main()
