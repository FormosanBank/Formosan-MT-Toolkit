"""FormosanBank translation demo: the four directional NLLB-600M models in one page."""
# ruff: noqa: I001  (spaces must be imported before torch)

from __future__ import annotations

import os
import sys
import unicodedata
from pathlib import Path

import spaces  # before torch: ZeroGPU patches CUDA at import
import gradio as gr
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSeq2SeqLM, NllbTokenizer

ORG = os.environ.get("MODEL_ORG", "FormosanBank")
MODELS = {
    "f2en": f"{ORG}/nllb200-formosan-en-spm8k",
    "en2f": f"{ORG}/nllb200-en-formosan-spm8k",
    "f2zh": f"{ORG}/nllb200-formosan-zh-spm8k",
    "zh2f": f"{ORG}/nllb200-zh-formosan-spm8k",
}
# Local checkpoint folders for testing, e.g. MODEL_DIR_F2EN=/path/to/best.
MODELS.update({d: os.environ[f"MODEL_DIR_{d.upper()}"] for d in MODELS if f"MODEL_DIR_{d.upper()}" in os.environ})

DIRECTIONS = {
    "Formosan → English": "f2en",
    "English → Formosan": "en2f",
    "Formosan → 中文": "f2zh",
    "中文 → Formosan": "zh2f",
}
SWAP = {"f2en": "en2f", "en2f": "f2en", "f2zh": "zh2f", "zh2f": "f2zh"}
MAJOR = {"en": ("eng", "eng_Latn"), "zh": ("zh", "zho_Hant")}

# Language: (code, dialects the models saw often enough to have their own tag, most training text first).
LANGUAGES = {
    "Amis": ("ami", ["Coastal", "Xiuguluan", "Southern", "Malan", "Hengchun"]),
    "Atayal": ("tay", ["Sekolik", "Wenshui", "YilanZeaol", "Zeaol", "Wanda", "FourSeasons"]),
    "Bunun": ("bnn", ["Junqun", "Tanqun", "Zhuoqun", "Kaqun", "Luanqun"]),
    "Kanakanavu": ("xnb", []),
    "Kavalan": ("ckv", []),
    "Paiwan": ("pwn", ["Northern", "Central", "Eastern", "Southern"]),
    "Puyuma": ("pyu", ["Nanwang", "Xiqun", "Zhiben", "Jianhe"]),
    "Rukai": ("dru", ["Wutai", "Wanshan", "Eastern", "Maolin", "Dona", "Dawu"]),
    "Saaroa": ("sxr", []),
    "Saisiyat": ("xsy", []),
    "Sakizaya": ("szy", []),
    "Seediq / Truku": ("trv", ["Truku", "Tegudaya", "Duda", "DeluValley"]),
    "Thao": ("ssf", []),
    "Tsou": ("tsu", []),
    "Yami / Tao": ("tao", []),
}
ANY_DIALECT = "Any"
MAX_LINES = 32

# The input normalizer and Chinese punctuation fix ship with every model repo.
_helpers = MODELS["f2en"]
if not Path(_helpers).is_dir():
    _helpers = snapshot_download(_helpers, allow_patterns=["*.py", "mt_standardization_profile.json"],
                                 local_dir="helpers")
sys.path.insert(0, _helpers)
from formosan_mt_inference import normalize_formosan, restore_chinese_punctuation  # noqa: E402

# Translation runs on the Space's CPU. On ZeroGPU every GPU call counts against the caller's
# daily quota, and visitors who are not logged in to Hugging Face get only a few runs a day,
# so the models never touch the GPU. ZeroGPU still requires one decorated function.
DEVICE = "cpu"
LOADED = {
    direction: (
        NllbTokenizer.from_pretrained(repo, use_fast=False),
        AutoModelForSeq2SeqLM.from_pretrained(repo).eval(),
    )
    for direction, repo in MODELS.items()
}
print(f"CPU threads available: {torch.get_num_threads()}, cores: {os.cpu_count()}", flush=True)


@spaces.GPU(duration=1)
def _zerogpu_placeholder() -> None:
    """Never called; ZeroGPU Spaces must define at least one GPU function."""


def clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def translate(text: str, direction_label: str, language: str, dialect: str, beams: int) -> str:
    """Translate text line by line between a Formosan language and English or Traditional Chinese.

    Args:
        text: One sentence per line, at most 32 lines.
        direction_label: One of the Direction choices, e.g. "Formosan → English".
        language: The Formosan language, e.g. "Amis".
        dialect: A dialect of that language, or "Any". Name one when translating into Formosan:
            without it the model has to guess which one you want.
        beams: Beam size from 1 to 6.
    """
    direction = DIRECTIONS[direction_label]
    if language not in LANGUAGES:
        raise gr.Error(f"Unknown language: {language}")
    code, known_dialects = LANGUAGES[language]
    lines = [clean(line) for line in (text or "").splitlines()]
    todo = [i for i, line in enumerate(lines) if line]
    if not todo:
        return ""
    if len(todo) > MAX_LINES:
        raise gr.Error(f"Please translate at most {MAX_LINES} lines at a time.")
    major_tag, major_lid = MAJOR[direction[-2:] if direction.startswith("f2") else direction[:2]]
    sources = [lines[i] for i in todo]
    if direction.startswith("f2"):
        try:
            sources = [normalize_formosan(s, code) for s in sources]
        except ValueError as error:
            raise gr.Error(str(error)) from error
    tokenizer, model = LOADED[direction]
    dialect_tag = "<dialect_default>"
    if dialect in known_dialects:
        candidate = f"<dialect_{dialect.lower()}>"
        if tokenizer.convert_tokens_to_ids(candidate) != tokenizer.unk_token_id:
            dialect_tag = candidate
    if direction.startswith("f2"):
        prefix, src_lid, tgt_lid = f"<to_{major_tag}> <src_{code}>", f"{code}_Latn", major_lid
    else:
        prefix, src_lid, tgt_lid = f"<to_{code}> <src_{major_tag}>", major_lid, f"{code}_Latn"
    tokenizer.src_lang = src_lid
    inputs = tokenizer([f"{prefix} {dialect_tag} {s}" for s in sources], return_tensors="pt", padding=True,
                       truncation=True, max_length=384).to(DEVICE)
    with torch.inference_mode():
        output = model.generate(**inputs, decoder_start_token_id=tokenizer.eos_token_id,
                                forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_lid),
                                max_new_tokens=256, num_beams=int(beams))
    decoded = tokenizer.batch_decode(output, skip_special_tokens=True)
    if direction == "f2zh":
        decoded = [restore_chinese_punctuation(d) for d in decoded]
    for i, translation in zip(todo, decoded, strict=True):
        lines[i] = translation.strip()
    return "\n".join(lines)


def dialects_for(language: str, direction_label: str):
    """Preselect a dialect when the model writes Formosan; when it reads Formosan, "Any" is fine."""
    known = LANGUAGES[language][1]
    writes_formosan = not DIRECTIONS[direction_label].startswith("f2")
    return gr.update(choices=[ANY_DIALECT, *known], value=known[0] if known and writes_formosan else ANY_DIALECT,
                     visible=bool(known))


def swap(direction_label: str, source: str, target: str):
    flipped = SWAP[DIRECTIONS[direction_label]]
    label = next(k for k, v in DIRECTIONS.items() if v == flipped)
    return label, target or source, ""


def placeholder(direction_label: str):
    hint = {"f2": "Type Formosan text", "en": "Type English text", "zh": "輸入中文"}
    return gr.update(placeholder=hint[DIRECTIONS[direction_label][:2]] + ", one sentence per line")


EXAMPLES = [
    ["Pa'araw cingra to demak nira.", "Formosan → English", "Amis", ANY_DIALECT],
    ["There are many beetles in the forest.", "English → Formosan", "Seediq / Truku", "Truku"],
    ["Where are you going today?", "English → Formosan", "Paiwan", "Northern"],
    ["他回家了。", "中文 → Formosan", "Amis", "Coastal"],
    ["我們明天一起去山上。", "中文 → Formosan", "Atayal", "Sekolik"],
    ["abonai aravac a sapoi.", "Formosan → 中文", "Paiwan", ANY_DIALECT],
]

CSS = """
.gradio-container {max-width: 980px !important; margin: auto}
#title h1 {font-size: 2rem; margin-bottom: .2rem}
#title p {color: var(--body-text-color-subdued); margin-top: 0}
#translate {min-height: 44px}
footer {display: none !important}
"""

THEME = gr.themes.Soft(primary_hue="emerald", neutral_hue="stone",
                       font=[gr.themes.GoogleFont("Noto Sans"), gr.themes.GoogleFont("Noto Sans TC"), "sans-serif"])

with gr.Blocks(title="Formosan Translation", theme=THEME, css=CSS) as demo:
    gr.Markdown(
        "# Formosan Translation\n"
        "Translate between 15 Formosan languages and English or Traditional Chinese. "
        "Research models from [FormosanBank](https://huggingface.co/FormosanBank); outputs are drafts.",
        elem_id="title",
    )
    with gr.Row():
        direction = gr.Radio(list(DIRECTIONS), value="Formosan → English", label="Direction", scale=3)
        language = gr.Dropdown(list(LANGUAGES), value="Amis", label="Formosan language", scale=2)
        # API callers set language and dialect together without the change event that
        # refreshes the choices, so any value is accepted and unknown ones mean "Any".
        dialect = gr.Dropdown([ANY_DIALECT, *LANGUAGES["Amis"][1]], value=ANY_DIALECT, label="Dialect", scale=1,
                              info="Choose one when translating into Formosan",
                              allow_custom_value=True)
    with gr.Row(equal_height=True):
        source = gr.Textbox(lines=6, label="Input", placeholder="Type Formosan text, one sentence per line")
        target = gr.Textbox(lines=6, label="Translation", interactive=False, show_copy_button=True)
    with gr.Row():
        swap_button = gr.Button("⇄ Swap", variant="secondary", scale=1)
        clear_button = gr.ClearButton([source, target], scale=1)
        run = gr.Button("Translate", variant="primary", elem_id="translate", scale=3)
    with gr.Accordion("Options", open=False):
        beams = gr.Slider(1, 6, value=4, step=1, label="Beam size (higher is slower and usually better)")
    gr.Examples(EXAMPLES, [source, direction, language, dialect], label="Examples")
    gr.Markdown(
        "**About.** Four NLLB-200 600M models fine-tuned on FormosanBank parallel text, one per direction: "
        + ", ".join(f"[{d}](https://huggingface.co/{m})" for d, m in MODELS.items() if "/" in m and not Path(m).exists())
        + ". Scores per language are on each model card. Low-resource translation makes mistakes; "
        "check with a fluent speaker before using a translation anywhere it matters. "
        "Licensed CC BY-NC 4.0, for non-commercial research and learning."
    )

    run.click(translate, [source, direction, language, dialect, beams], target, concurrency_limit=1)
    source.submit(translate, [source, direction, language, dialect, beams], target, concurrency_limit=1)
    # .input fires only for the visitor's own choices, so examples keep the dialect they set.
    language.input(dialects_for, [language, direction], dialect)
    direction.input(dialects_for, [language, direction], dialect)
    direction.change(placeholder, direction, source)
    swap_button.click(swap, [direction, source, target], [direction, source, target]).then(
        dialects_for, [language, direction], dialect)

if __name__ == "__main__":
    demo.queue(max_size=32).launch()
