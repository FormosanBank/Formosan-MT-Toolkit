#!/usr/bin/env python3
"""Package and optionally publish one four-direction Formosan MT flight."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from experiment_config import load_profile, profile_record, sha256_file
from mt_common import CODE_TO_LID, FORMOSAN_CODES, LANG_CODE_TO_CANON
from mt_metrics import METRIC_NAMES, headline_metric, is_chinese_output

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENT_ROOT.parent
MT_STANDARDIZER = PROJECT_ROOT / "scripts/local/mt_standardization.py"
MT_INFERENCE = EXPERIMENT_ROOT / "scripts/formosan_mt_inference.py"
MT_PROFILE = PROJECT_ROOT / "config/mt_standardization.json"


@dataclass(frozen=True)
class Direction:
    code: str
    title: str
    target_lang: str
    source_example: str


DIRECTIONS = {
    "f2en": Direction("f2en", "Formosan to English", "english", "Pa'araw cingra."),
    "en2f": Direction("en2f", "English to Formosan", "english", "He went home."),
    "f2zh": Direction("f2zh", "Formosan to Traditional Chinese", "chinese", "Pa'araw cingra."),
    "zh2f": Direction("zh2f", "Traditional Chinese to Formosan", "chinese", "他回家了。"),
}

NLLB_LIDS = {code: CODE_TO_LID[code] for code in FORMOSAN_CODES}

NLLB_REPO_STEMS = {
    "f2en": "formosan-en-spm8k",
    "en2f": "en-formosan-spm8k",
    "f2zh": "formosan-zh-spm8k",
    "zh2f": "zh-formosan-spm8k",
}

SPACE_URL = "https://huggingface.co/spaces/hunterschep/formosan-mt"

NLLB_REPO_PREFIXES = {
    "nllb-600m": "nllb200",
    "nllb-1.3b": "nllb200-1.3b",
    "nllb-3.3b": "nllb200-3.3b",
}

REQUIRED_FILES = {
    "config.json",
    "experiment_metadata.json",
    "generation_config.json",
    "tokenizer_config.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recipe_slug(recipe_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", recipe_id.lower()).strip("_")


def repo_name(direction: str, profile: dict) -> str:
    try:
        prefix = NLLB_REPO_PREFIXES[profile["model_variant"]]
    except KeyError as exc:
        raise ValueError(
            "Publication requires a supported NLLB model variant"
        ) from exc
    return f"{prefix}-{NLLB_REPO_STEMS[direction]}"


def validate_checkpoint(path: Path) -> list[Path]:
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(item for item in path.iterdir() if item.is_file())
    names = {item.name for item in files}
    missing = REQUIRED_FILES - names
    if missing:
        raise RuntimeError(f"Checkpoint {path} is missing: {sorted(missing)}")
    if not any(item.name.endswith(".safetensors") for item in files):
        raise RuntimeError(f"Checkpoint {path} has no safetensors weights")
    if not (
        "sentencepiece.bpe.model" in names
        or "spiece.model" in names
        or "tokenizer.json" in names
    ):
        raise RuntimeError(f"Checkpoint {path} has no tokenizer model")
    return files


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def nllb_usage(spec: Direction) -> str:
    major_lid = "eng_Latn" if spec.target_lang == "english" else "zho_Hant"
    major_tag = "eng" if spec.target_lang == "english" else "zh"
    if spec.code.startswith("f2"):
        source_lid = "NLLB_LIDS[lang_code]"
        target_lid = repr(major_lid)
        prefix = f"<to_{major_tag}> <src_{{lang_code}}>"
    else:
        source_lid = repr(major_lid)
        target_lid = "NLLB_LIDS[lang_code]"
        prefix = f"<to_{{lang_code}}> <src_{major_tag}>"
    restores_punctuation = is_chinese_output(spec.code)
    helper_names = "normalize_formosan" + (
        ", restore_chinese_punctuation" if restores_punctuation else ""
    )
    # The input normalizer ships as a module in the model repo.
    helper_import = (
        "\n# Formosan input is normalized with the helper shipped in this repo.\n"
        "sys.path.insert(0, snapshot_download(model_id, allow_patterns=[\"*.py\", "
        "\"mt_standardization_profile.json\"]))\n"
        f"from formosan_mt_inference import {helper_names}  # noqa: E402\n\n"
        if spec.code.startswith("f2")
        else ""
    )
    header_imports = (
        "import sys\n\nimport torch\nfrom huggingface_hub import snapshot_download\n"
        if spec.code.startswith("f2")
        else "import torch\n"
    )
    decoded = "tokenizer.batch_decode(output, skip_special_tokens=True)[0]"
    if restores_punctuation:
        decoded = f"restore_chinese_punctuation({decoded})"
    normalization_line = (
        "    text = normalize_formosan(text, lang_code)\n"
        if spec.code.startswith("f2")
        else ""
    )
    return f"""```python
{header_imports}from transformers import AutoModelForSeq2SeqLM, NllbTokenizer

model_id = "REPLACE_MODEL_ID"
{helper_import}tokenizer = NllbTokenizer.from_pretrained(model_id, use_fast=False)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
model.to("cuda" if torch.cuda.is_available() else "cpu")
NLLB_LIDS = {NLLB_LIDS!r}

def translate(text, lang_code, dialect="default"):
{normalization_line.rstrip()}
    tokenizer.src_lang = {source_lid}
    dialect_tag = f"<dialect_{{dialect}}>"
    if tokenizer.convert_tokens_to_ids(dialect_tag) == tokenizer.unk_token_id:
        dialect_tag = "<dialect_default>"
    prompt = f"{prefix} {{dialect_tag}} {{text}}"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        decoder_start_token_id=tokenizer.eos_token_id,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids({target_lid}),
        max_new_tokens=256,
        num_beams=4,
    )
    return {decoded}

print(translate({spec.source_example!r}, "ami"))
```"""


def corpus_record(manifest: dict, target_lang: str) -> dict:
    corpora = manifest["corpora"]
    if target_lang in corpora:
        return corpora[target_lang]
    suffix = "_en" if target_lang == "english" else "_zh"
    matches = [
        value
        for key, value in corpora.items()
        if key.endswith(suffix)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Cannot identify {target_lang} corpus in publication manifest"
        )
    return matches[0]


def corpus_release_id(corpus: dict) -> str | None:
    """Return the immutable release directory recorded in a corpus path."""
    parts = Path(str(corpus.get("path", ""))).parts
    try:
        return parts[parts.index("releases") + 1]
    except (ValueError, IndexError):
        return None


def model_name_prefix(repo_id: str) -> str:
    """Return `org/nllb200` from `org/nllb200-formosan-en-spm8k`."""
    org, name = repo_id.split("/", 1)
    for stem in NLLB_REPO_STEMS.values():
        if name.endswith(f"-{stem}"):
            return f"{org}/{name.removesuffix(f'-{stem}')}"
    raise ValueError(f"Unexpected model repo name: {repo_id}")


def metric_header(headline: str) -> str:
    return " | ".join(f"{name} (headline)" if name == headline else name for name in METRIC_NAMES)


def metric_cells(values: dict) -> str:
    return " | ".join(f"{values[name]:.2f}" for name in METRIC_NAMES)


def dialect_section(metrics: dict, headline: str) -> str:
    """Compare scores with and without the dialect in the prompt, for languages that have several."""
    named = (metrics.get("by_metadata_mode") or {}).get("oracle", {}).get("by_dialect", {})
    dialects: dict[str, list[str]] = {}
    for key in sorted(named):
        code, dialect = key.split("/", 1)
        if dialect not in {"unknown", "default"}:
            dialects.setdefault(code, []).append(dialect)
    rows = "\n".join(
        f"| {LANG_CODE_TO_CANON[code].title()} (`{code}`) | `{dialect.lower()}` | "
        f"{named[f'{code}/{dialect}']['samples']:,} | "
        f"{metrics['by_dialect'][f'{code}/{dialect}'][headline]:.1f} | {named[f'{code}/{dialect}'][headline]:.1f} |"
        for code, names in dialects.items()
        if len(names) > 1
        for dialect in names
    )
    if not rows:
        return ""
    return f"""
### Scores by dialect

{headline} when the prompt uses `default` and when it names the dialect.

| Language | Dialect | Test sentences | `default` | Dialect named |
|---|---|---:|---:|---:|
{rows}
"""


def render_card(
    *,
    spec: Direction,
    repo_id: str,
    profile: dict,
    metrics: dict,
    metadata: dict,
    manifest: dict,
    run_stamp: str,
) -> str:
    global_metrics = metrics["global"]
    corpus = corpus_record(manifest, spec.target_lang)
    usage = nllb_usage(spec).replace("REPLACE_MODEL_ID", repo_id)
    by_language = "\n".join(
        f"| {LANG_CODE_TO_CANON[code].title()} (`{code}`) | {metrics['by_language'][code]['samples']:,} | "
        f"{metric_cells(metrics['by_language'][code])} |"
        for code in FORMOSAN_CODES
        if code in metrics.get("by_language", {})
    )
    macro = metrics.get("macro_by_language") or {}
    macro_row = (
        f"| Hard test, macro average over {macro['groups']} languages | "
        f"{metric_cells(macro)} |\n"
        if macro
        else ""
    )
    named = (metrics.get("metadata_modes") or {}).get("oracle")
    named_macro = (metrics.get("by_metadata_mode") or {}).get("oracle", {}).get("macro_by_language")
    named_rows = f"| Hard test, dialect named | {metric_cells(named)} |\n" if named else ""
    if named_macro:
        named_rows += (
            f"| Hard test, dialect named, macro average over {named_macro['groups']} languages | "
            f"{metric_cells(named_macro)} |\n"
        )
    validation = metadata.get("validation", {})
    selected = validation.get("generation", {}).get("global", {})
    selected_cells = metric_cells({name: selected.get(name, float("nan")) for name in METRIC_NAMES})
    headline = headline_metric(spec.code)
    headline_note = (
        " chrF++ adds word n-grams, and an unspaced Chinese sentence is about one"
        " word, so chrF2 is the more informative score. Scores are computed after"
        " restoring full-width Chinese punctuation, which the tokenizer turns into ASCII."
        if headline == "chrF2"
        else ""
    )
    base = profile["base_model"]["name"]
    base_revision = profile["base_model"]["revision"]
    tokenizer_note = "Formosan-aware 8k SentencePiece vocabulary extension"
    prefix = model_name_prefix(repo_id)
    companion_ids = {
        other.code: f"{prefix}-{NLLB_REPO_STEMS[other.code]}"
        for other in DIRECTIONS.values()
    }
    companions = "\n".join(
        f"| {other.title} | **this model** |"
        if other.code == spec.code
        else f"| {other.title} | [`{companion_ids[other.code]}`](https://huggingface.co/{companion_ids[other.code]}) |"
        for other in DIRECTIONS.values()
    )
    language_names = ", ".join(
        f"{LANG_CODE_TO_CANON[code].title()} (`{code}`)" for code in FORMOSAN_CODES
    )
    languages = (*FORMOSAN_CODES, "en" if spec.target_lang == "english" else "zh")
    language_yaml = "\n".join(f"- {code}" for code in languages)
    headline_mode = metrics.get("headline_metadata_mode", "default")
    training = profile["training_defaults"]
    split_policy = profile.get("splits", {})
    ratios = split_policy.get("ratios_by_target", {}).get(spec.target_lang, {})
    human_split = " / ".join(
        f"{float(ratios[key]):.0%} {label}"
        for key, label in (
            ("train", "train"),
            ("validate", "validate"),
            ("test", "test"),
        )
        if key in ratios
    )
    sampling_alpha = float(training.get("language_sampling_alpha", 1.0))
    lexical_weight = float(training.get("lexical_row_sampling_weight", 1.0))
    single_word_weight = float(training.get("single_word_row_sampling_weight", 1.0))
    lr_schedule = training.get("lr_scheduler", "constant")
    dialect_dropout = float(training.get("dialect_tag_dropout", 0.0))
    dialect_alpha = float(training.get("dialect_sampling_alpha", 1.0))
    dialect_sampling = (
        f"Within a language, dialects are sampled with\nalpha {dialect_alpha:g}, so small dialects are seen more often too. "
        if dialect_alpha < 1
        else ""
    )
    selection_mode = ", dialect named" if training.get("validation_metadata_mode") == "oracle" else ""
    release_id = corpus_release_id(corpus)
    release_row = (
        f"| Corpus release | `{release_id}` |\n" if release_id else ""
    )
    source_commit = manifest.get("source_git_commit")
    source_commit_row = (
        f"| Training code commit | `{source_commit}` |\n"
        if source_commit
        else ""
    )
    corpus_validation = corpus["validation"]
    confidence = metrics.get("bootstrap_95_ci") or {}
    confidence_metrics = confidence.get("metrics") or {}
    confidence_table = ""
    if confidence_metrics:
        confidence_rows = "\n".join(
            f"| {name} | {values['lower']:.2f} | {values['upper']:.2f} |"
            for name, values in confidence_metrics.items()
        )
        confidence_table = f"""

### Confidence intervals

Stratified bootstrap, {confidence['samples']:,} samples, 95% confidence.

| Metric | Lower | Upper |
|---|---:|---:|
{confidence_rows}
"""
    elif confidence.get("status") == "skipped":
        confidence_table = "\nBootstrap confidence intervals were not requested for this release.\n"
    dialect_note = (
        "Use `default` when the dialect is unknown."
        if spec.code.startswith("f2")
        else "**Name the dialect** for a language that has several. With `default` the model\n"
        "has to guess which one you want, and the output is often in another dialect."
    )
    model_name = repo_id.split("/", 1)[-1]
    return f"""---
license: cc-by-nc-4.0
library_name: transformers
pipeline_tag: translation
base_model: {base}
language:
{language_yaml}
tags:
- translation
- nllb-200
- formosan-languages
- low-resource
metrics:
- bleu
- chrf
- ter
model-index:
- name: {model_name}
  results:
  - task:
      type: translation
      name: Translation
    dataset:
      name: FormosanBank private no-Bible hard test
      type: private-no-bible-hard-test
      split: test
    metrics:
    - type: bleu
      name: sacreBLEU
      value: {global_metrics['BLEU']:.6f}
    - type: chrf
      name: chrF++
      value: {global_metrics['chrF++']:.6f}
    - type: chrf
      name: chrF2
      value: {global_metrics['chrF2']:.6f}
    - type: ter
      name: TER
      value: {global_metrics['TER']:.6f}
---

# {model_name}

Translates **{spec.title.replace("Formosan", "15 Formosan languages", 1)}**.
Fine-tuned from [`{base}`](https://huggingface.co/{base}) by
[FormosanBank](https://huggingface.co/FormosanBank) on human translations
from FormosanBank, plus synthetic pivot pairs used only for training.

**Try it:** the [Formosan translation demo]({SPACE_URL}) runs this model and
its three companions in one page.

| Direction | Model |
|---|---|
{companions}

Languages: {language_names}.

**Release:** `{run_stamp}`, recipe `{profile['recipe_id']}`, checkpoint chosen
on validation at step {metadata['step']:,}.

The model extends NLLB with a {tokenizer_note} and takes explicit direction,
source-language and dialect tags. Training samples languages with temperature
alpha {sampling_alpha:g}, so small languages are seen more often than their
share of the data. {dialect_sampling}Dialect tags are dropped {dialect_dropout:.0%} of the time,
so `default` is accepted when the dialect is unknown. The weights are public. The
training corpus is available to FormosanBank members through the
access-controlled
[`FormosanBank/formosan-mt-private`](https://huggingface.co/datasets/FormosanBank/formosan-mt-private)
dataset.

## Model details

| Item | Value |
|---|---|
| Base revision | `{base_revision}` |
{release_row}{source_commit_row}| Total corpus rows | {corpus['rows']:,} |
| Training rows | {corpus['splits']['train']:,} |
| Human split policy | {human_split or 'Not recorded'} |
| Synthetic evaluation policy | `{split_policy.get('synthetic_eval_policy', 'not recorded')}` |
| Language sampling alpha | {sampling_alpha:g} |
| Dialect sampling alpha | {dialect_alpha:g} |
| Sentence / lexical sampling weight | 1.0 / {lexical_weight:g} |
| Single-word sentence row weight | {single_word_weight:g} |
| Learning-rate schedule | {lr_schedule} |
| Dialect-tag dropout | {dialect_dropout:.0%} |
| Training budget | {int(training.get('steps', 0)):,} updates |
| Effective batch size | {training['effective_batch_size']:,} |
| Maximum sequence length | {training['max_length']:,} |
| Learning rate | {training['learning_rate']:.2g} |
| Precision | `{training['precision']}` |
| Checkpoint selection | Validation `{training['best_metric']}`{selection_mode} |
| Formosan text | `kindOf=standard`, `{profile['mt_standardization']['id']}` |
| Corpus SHA-256 | `{corpus['sha256']}` |
| Training profile SHA-256 | `{metrics['profile']['sha256']}` |

## Usage

{usage}

The direction, source-language, and dialect tags are part of the training
contract. {dialect_note} This model does not use domain or repository tags.

## Evaluation

The best checkpoint was selected on validation chrF2. Test and validation
contain only eligible, human-translated sentence pairs. Synthetic pivots and
lexical entries are train-only.
The headline result uses `{headline_mode}` metadata controls (the default
dialect only), so it does not assume access to test-set dialect labels or any
inferred domain metadata.

| Split | Rows |
|---|---:|
| Train | {corpus['splits']['train']:,} |
| Test | {corpus['splits']['test']:,} |
| Validate | {corpus['splits']['validate']:,} |

The headline metric for this direction is {headline}.{headline_note}

| Scope | {metric_header(headline)} |
|---|---:|---:|---:|---:|
| Hard test | {metric_cells(global_metrics)} |
{macro_row}{named_rows}| Selection validation{selection_mode} | {selected_cells} |

Test empty-output rate: {global_metrics.get('empty_output_rate', 0.0):.4%}.
{confidence_table}

Metric signatures:

- chrF++: `{global_metrics['signatures']['chrF++']}`
- BLEU: `{global_metrics['signatures']['BLEU']}`
- chrF2: `{global_metrics['signatures']['chrF2']}`
- TER: `{global_metrics['signatures']['TER']}`

| Language | Test sentences | {metric_header(headline)} |
|---|---:|---:|---:|---:|---:|
{by_language}
{dialect_section(metrics, headline)}
The corpus gate applies `{human_split or 'the recorded target-specific split'}`
to deduplicated human pairs within each language and source where capacity
permits. Synthetic pivots are appended to training after that split. Evaluation
is sentence-only and contains no lexical or synthetic rows. Standard-tier
Formosan text is normalized with `{profile['mt_standardization']['id']}`.
The release requires zero exact, skeleton, one-edit, or configured high
character n-gram train/evaluation conflicts. Document overlap is diagnostic.

| Leakage check | Train/evaluation conflicts |
|---|---:|
| Exact | {corpus_validation['exact_overlap']:,} |
| Skeleton | {corpus_validation['skeleton_overlap']:,} |
| One edit | {corpus_validation['one_edit_conflicts']:,} |
| Character n-gram | {corpus_validation['character_ngram_conflicts']:,} |
| Document overlap (diagnostic) | {corpus_validation['document_overlap']:,} |

See `eval/metrics.json` for sacreBLEU signatures, per-language, source-corpus,
dialect, and length diagnostics. `publication.json` records the corpus,
profile, run, and checkpoint hashes used for this release.

## Intended use

This model supports research, corpus development, and assisted translation for
the 15 included Formosan languages. It is designed for the exact prompt and
generation contract shown above.

## Limitations

Outputs require review by someone who knows the language. Aggregate metrics hide large
differences among languages and source collections. This model is not suitable
for authoritative, medical, legal, or safety-critical translation.
"""


def public_metrics(
    metrics: dict,
    *,
    repo_id: str,
    corpus_name: str,
    target_lang: str,
) -> dict:
    """Remove machine-local paths while preserving evaluation provenance."""
    output = json.loads(json.dumps(metrics))
    output["input"] = f"{corpus_name}:{target_lang}"
    output["model"] = repo_id
    output["tokenizer"] = repo_id
    if isinstance(output.get("profile"), dict):
        output["profile"]["path"] = "training_profile.json"
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-stamp")
    parser.add_argument("--checkpoint", choices=["best", "final"], default="best")
    parser.add_argument("--organization", default="FormosanBank")
    parser.add_argument(
        "--directions",
        nargs="+",
        choices=tuple(DIRECTIONS),
        default=list(DIRECTIONS),
        help="Directions to package and publish (default: all four)",
    )
    parser.add_argument("--publish", action="store_true")
    return parser.parse_args()


def prepare_direction(
    args: argparse.Namespace,
    spec: Direction,
    *,
    profile: dict,
    manifest: dict,
    run_stamp: str,
) -> dict:
    slug = recipe_slug(profile["recipe_id"])
    source = (
        args.artifact_root
        / f"{slug}_{spec.code}_{run_stamp}"
        / args.checkpoint
    )
    metrics_path = (
        args.metrics_root
        / f"{slug}_{spec.code}_{args.checkpoint}_{run_stamp}"
        / "metrics.json"
    )
    files = validate_checkpoint(source)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metadata = json.loads(
        (source / "experiment_metadata.json").read_text(encoding="utf-8")
    )
    expected_mt_standard = profile["mt_standardization"]
    if (
        metrics.get("direction") != spec.code
        or metadata.get("direction") != spec.code
        or metrics.get("model_family") != "nllb"
        or metrics.get("model_variant") != profile["model_variant"]
        or metadata.get("model_variant") != profile["model_variant"]
        or metrics.get("mt_standardization") != expected_mt_standard
        or metadata.get("mt_standardization") != expected_mt_standard
    ):
        raise RuntimeError(
            f"Direction/NLLB/MT-standard mismatch for {spec.code}"
        )
    expected_test_rows = int(
        corpus_record(manifest, spec.target_lang)["splits"]["test"]
    )
    if int(metrics.get("samples", -1)) != expected_test_rows:
        raise RuntimeError(
            f"Test row mismatch for {spec.code}: "
            f"{metrics.get('samples')} != {expected_test_rows}"
        )

    name = repo_name(spec.code, profile)
    repo_id = f"{args.organization}/{name}"
    corpus = corpus_record(manifest, spec.target_lang)
    output = args.output_root / name
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    for path in files:
        link_or_copy(path, output / path.name)
    for source_path, output_name in (
        (MT_STANDARDIZER, "mt_standardization.py"),
        (MT_INFERENCE, "formosan_mt_inference.py"),
        (MT_PROFILE, "mt_standardization_profile.json"),
        (args.profile, "training_profile.json"),
    ):
        if not source_path.is_file():
            raise RuntimeError(
                f"Missing inference standardization artifact: {source_path}"
            )
        link_or_copy(source_path, output / output_name)
    (output / "eval").mkdir()
    published_metrics = public_metrics(
        metrics,
        repo_id=repo_id,
        corpus_name=manifest["corpus_name"],
        target_lang=spec.target_lang,
    )
    (output / "eval" / "metrics.json").write_text(
        json.dumps(published_metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    publication = {
        "schema_version": 2,
        "repo_id": repo_id,
        "direction": spec.code,
        "model_variant": profile["model_variant"],
        "run_stamp": run_stamp,
        "source_git_commit": manifest.get("source_git_commit"),
        "checkpoint": args.checkpoint,
        "checkpoint_step": metadata["step"],
        "corpus": {
            "name": manifest["corpus_name"],
            "release": corpus_release_id(corpus),
            "target_lang": spec.target_lang,
            "rows": corpus["rows"],
            "splits": corpus["splits"],
            "sha256": corpus["sha256"],
        },
        "training": {
            "language_sampling_alpha": profile["training_defaults"].get(
                "language_sampling_alpha"
            ),
            "dialect_sampling_alpha": profile["training_defaults"].get(
                "dialect_sampling_alpha"
            ),
            "lexical_row_sampling_weight": profile["training_defaults"].get(
                "lexical_row_sampling_weight"
            ),
            "single_word_row_sampling_weight": profile["training_defaults"].get(
                "single_word_row_sampling_weight"
            ),
            "lr_scheduler": profile["training_defaults"].get("lr_scheduler"),
            "dialect_tag_dropout": profile["training_defaults"].get(
                "dialect_tag_dropout"
            ),
            "split_policy": profile.get("splits"),
        },
        "evaluation": {
            "samples": metrics["samples"],
            "metrics_sha256": sha256(metrics_path),
            "headline_metadata_mode": metrics.get(
                "headline_metadata_mode", "default"
            ),
        },
        "profile_sha256": sha256_file(args.profile),
        "base_model": profile["base_model"],
        "mt_standardization": profile["mt_standardization"],
        "run_contract_sha256": metadata["run_contract_sha256"],
    }
    (output / "publication.json").write_text(
        json.dumps(publication, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "README.md").write_text(
        render_card(
            spec=spec,
            repo_id=repo_id,
            profile=profile,
            metrics=metrics,
            metadata=metadata,
            manifest=manifest,
            run_stamp=run_stamp,
        ),
        encoding="utf-8",
    )
    (output / ".gitattributes").write_text(
        "*.safetensors filter=lfs diff=lfs merge=lfs -text\n"
        "*.model filter=lfs diff=lfs merge=lfs -text\n",
        encoding="utf-8",
    )
    return {
        "direction": spec.code,
        "repo_id": repo_id,
        "step": metadata["step"],
        "files": {
            str(path.relative_to(output)): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in sorted(output.rglob("*"))
            if path.is_file()
        },
    }


def main() -> None:
    args = parse_args()
    profile = load_profile(args.profile)
    if sha256_file(MT_PROFILE) != profile["mt_standardization"]["sha256"]:
        raise RuntimeError(
            "Experiment profile does not pin the repository MT standardization profile"
        )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    run_stamp = args.run_stamp or manifest["run_stamp"]
    if manifest["run_stamp"] != run_stamp:
        raise RuntimeError("Manifest run stamp does not match --run-stamp")
    if manifest.get("recipe_id", profile["recipe_id"]) != profile["recipe_id"]:
        raise RuntimeError("Manifest and profile recipes differ")

    args.output_root.mkdir(parents=True, exist_ok=True)
    release = {
        "schema_version": 3,
        "run_stamp": run_stamp,
        "corpus": manifest["corpus_name"],
        "checkpoint_policy": args.checkpoint,
        "model_family": profile["model_family"],
        "model_variant": profile["model_variant"],
        "mt_standardization": profile["mt_standardization"],
        "profile": profile_record(args.profile),
        "models": [
            prepare_direction(
                args,
                DIRECTIONS[code],
                profile=profile,
                manifest=manifest,
                run_stamp=run_stamp,
            )
            for code in args.directions
        ],
    }
    release_path = args.output_root / "release_manifest.json"
    release_path.write_text(
        json.dumps(release, indent=2) + "\n",
        encoding="utf-8",
    )

    if args.publish:
        from huggingface_hub import HfApi

        api = HfApi()
        for item in release["models"]:
            repo_id = item["repo_id"]
            api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
            commit = api.upload_folder(
                repo_id=repo_id,
                folder_path=args.output_root / repo_id.split("/", 1)[1],
                delete_patterns="*",
                commit_message=(
                    f"Publish {profile['recipe_id']} "
                    f"{args.checkpoint} checkpoint ({run_stamp})"
                ),
            )
            item["published_commit"] = commit.oid
            release_path.write_text(
                json.dumps(release, indent=2) + "\n",
                encoding="utf-8",
            )

    print(json.dumps(release, indent=2))


if __name__ == "__main__":
    main()
