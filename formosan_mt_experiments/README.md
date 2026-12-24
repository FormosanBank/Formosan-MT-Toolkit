# Formosan MT Experiments

This package trains and evaluates directional NLLB-200 and MiLMMT models from
a completed corpus pipeline v3 bundle.

## Directions

| ID | Source | Target |
|---|---|---|
| `f2en` | Formosan | English |
| `en2f` | English | Formosan |
| `f2zh` | Formosan | Traditional Chinese |
| `zh2f` | Traditional Chinese | Formosan |

NLLB inputs use target, source-language, and dialect controls:

```text
<to_eng> <src_ami> <dialect_coastal> Pa'araw cingra.
```

Training selects languages with probability proportional to
`training_rows^0.5`. Within the selected language, sentence rows have weight
`1.0` and explicit standalone lexeme or morpheme rows have weight `0.25`.
Repository names, source paths, and guessed domains do not affect training
probability or model inputs.

## Required Corpus Contract

Use only `big_corpus_<en|zh>_in_domain_hard.csv` from a completed v3 provenance
bundle. Before model setup, `scripts/validate_experiment.py` verifies:

`in_domain_hard` is a retained artifact name. It does not indicate inferred
domain labels; the corpus and model contracts contain no domain classifier or
domain tags.

- the corpus, profile, standardization namespace, and artifact hashes;
- within a cap of 90% of each language's eligible sentences, 70/10/20
  train/validation/test proportions from deduplicated human English
  pairs and 85/5/10 from deduplicated human Chinese pairs in every language,
  with capacity-aware source-corpus representation;
- human sentence references only in evaluation; synthetic pivots and `ver=alt`
  FORM variant augmentation rows are appended to training after the human
  split, and a variant is dropped when its base row is in validation or test;
- evaluation rows sampled uniformly from eligible sentences within each
  language and source, never ranked by length;
- no lexical, morpheme, short, or ambiguous-normalization
  evaluation rows;
- zero exact, skeleton, one-edit, and configured character n-gram conflicts
  across split boundaries.

Document overlap is diagnostic rather than a gate because a source corpus may
store thousands of independent records in one XML file.

The local release pipeline also runs per-language TAME-MT exposure checks in
both translation directions. Tokenizer/model setup consumes training rows only.

## Optional Held-Out Source Tier

Build `big_corpus_<en|zh>_heldout_source.csv` with:

```bash
python scripts/build_experiment_splits.py \
  --input <build>/pivot_corpora_final/big_corpus_en.csv \
  --output-dir <out> \
  --target-lang english \
  --tiers in_domain_hard,heldout_source
```

The tier withholds whole source corpora per language: at least 100 human
sentence pairs and at most 15% of the language total, taken in seeded order
until the withheld total reaches the language test ratio. Withheld sources are
absent from train and validation; their eligible human sentences form the test
set. Near-duplicate conflicts with the remaining sources are excluded, and a
language with no qualifying source is recorded as skipped. The report records
every chosen source and its size. Validate the tier with
`validate_experiment.py --heldout-source-report report_heldout_source.json`.
The default `--tiers in_domain_hard` output does not change. The training
contract and Slurm launchers do not accept this tier yet.

## Profiles

These pinned profiles use the same NLLB corpus, tokenizer, and generation
contracts:

| Profile | Official base | Microbatch / accumulation | Default GPU constraint |
|---|---|---:|---|
| `default_experiment.json` | distilled 600M | 32 / 2 | 40GB, 80GB, or 144GB |
| `nllb_600m_dialect_experiment.json` | distilled 600M | 32 / 2 | 80GB or 144GB |
| `nllb_1_3b_experiment.json` | 1.3B | 16 / 4 | 80GB or 144GB |
| `nllb_3_3b_experiment.json` | 3.3B | 8 / 8 | 144GB |

All use 300,000 maximum updates, effective batch 64, 384-token source
and target limits, learning rate `2e-5`, and validation chrF2 checkpoint
selection. The larger profiles enable gradient checkpointing. The 3.3B
checkpoint is the official model commonly shortened to "NLLB 3B."

The 600M recipe is `nllb200-spm8k-directional-v10`. It differs from v9, used
by the models published in August 2026, in four ways: the tokenizer adds
missing target-text characters, Chinese output gets full-width punctuation
back before scoring, `f2zh` reports chrF2 as its headline, and the last five
evaluation checkpoints are kept for averaging. Training data, sampling, and
optimization are unchanged. v9 and v10 scores are not directly comparable;
score both systems on the same test rows with the same post-processing.

### Dialects

Atayal, Rukai, Bunun, Seediq, Amis, Paiwan, and Puyuma have four to six
labeled dialects each. When a model writes one of them and the prompt says
`<dialect_default>`, it has to guess the dialect, usually the largest one, and
is then scored against another. On 100 test sentences per dialect, naming the
right dialect raised v10 BLEU from 7.5 to 12.5 for `en2f` and from 9.1 to 12.2
for `zh2f`; naming a wrong one lowered it to about 6.

`nllb_600m_dialect_experiment.json` (recipe v11) is for the two directions that
write Formosan. It changes three settings from v10:

- `dialect_sampling_alpha` 0.5: within a language, a dialect is drawn in
  proportion to its share^0.5, so small dialects are seen more often.
- `dialect_tag_dropout` 0.1 instead of 0.25.
- `validation_metadata_mode` `oracle`: checkpoints are chosen with the dialect
  named, which is how the model should be used.

It reports scores with and without the dialect. On the full test sets, v10 to
v11 with the dialect named:

| Direction | BLEU | chrF++ | Published recipe |
|---|---:|---:|---|
| `en2f` | 12.6 to 13.2 | 38.0 to 38.6 | v11 |
| `zh2f` | 17.2 to 16.8 | 42.7 to 42.2 | v10 |

v11 helps most small dialects in both directions and costs some of the largest
ones (Nanwang Puyuma, Wutai Rukai, Junqun Bunun). For `zh2f`, where the largest
dialects hold most of the data, the loss is bigger than the gain.

Train only those directions:

```bash
PROFILE="$EXP_DIR/configs/nllb_600m_dialect_experiment.json" \
TRAIN_DIRECTIONS="en2f zh2f" \
CORPUS_NAME=public_no_bible RUN_STAMP=$(date +%Y%m%d-%H%M%S) \
  slurm/submit_directional_experiment.sh
```

NLLB generation starts the decoder with EOS and selects the target with
`forced_bos_token_id`. `scripts/nllb_runtime.py` owns this runtime contract.

`configs/milmmt_1b_experiment.json` is the experimental MiLMMT recipe:

| Setting | Value |
|---|---:|
| Base model | MiLMMT-46-1B-v1.0, pinned revision |
| Tokenizer | Native Gemma 3 tokenizer |
| Objective | Full-parameter response-only causal SFT |
| Max updates | 300,000 |
| Microbatch / accumulation | 32 / 2 |
| Effective batch | 64 |
| Maximum length | 512 |
| Learning rate | `2e-5` |
| Optimizer / schedule | AdamW / inverse square root |
| Precision | bf16 |
| Validation / test beam | 2 / 4 |
| Checkpoint selection | Validation chrF2 |

MiLMMT follows its official language-name prompt. Formosan names are learned
during fine-tuning because the released model does not claim native Formosan
support. The initial recipe intentionally omits metadata context and does not
merge the NLLB SPM8k vocabulary.

### Training Options

Three options default to the baseline recipe, so baselines are unchanged. Each
is meant to be tested alone after the baselines.

| Option | Profile field | CLI / Slurm | Default |
|---|---|---|---|
| Learning-rate schedule: `constant`, `linear` (zero at `--steps`), `inverse_sqrt` | `training_defaults.lr_scheduler` | `--lr-schedule` / `LR_SCHEDULE` | `constant` for NLLB, `inverse_sqrt` for MiLMMT |
| Weight for sentence rows whose Formosan text is one word (same word count as corpus statistics) | `training_defaults.single_word_row_sampling_weight` | `--single-word-row-sampling-weight` / `SINGLE_WORD_ROW_SAMPLING_WEIGHT` | `1.0` |
| Base NLLB language code that seeds new Formosan codes (setup only) | `tokenizer.language_code_init_from` | `setup_formosan_nllb200.py --language-code-source` | `eng_Latn` |

The values are recorded in `run_config.json`, the run contract (schedule and
weight), the setup manifest (language code), and the model card. The learning
rate schedule is architecture-specific, so it is not a matched field in the
MiLMMT comparison. The single-word weight is matched.

### NLLB Comparison Contract

The MiLMMT profile is tied to the production NLLB profile. Both receive at
most 19.2 million sampled sentence presentations: 300,000 updates with an
effective batch of 64. They also share the learning rate, warmup, language
sampling, source weighting, validation cadence and sample, beam widths,
checkpoint metric, early-stopping window, and final generation controls.
Profile loading fails if a declared matched field drifts.

Architecture-specific settings remain native. NLLB uses its Formosan SPM8k
tokenizer, language/dialect control tokens, Adafactor, label smoothing, and
encoder-decoder loss. MiLMMT uses its unchanged Gemma tokenizer, Xiaomi
language-name prompt plus a dialect line, AdamW with inverse-square-root decay,
response-only causal loss, and fused optimizer kernels. Gradient checkpointing
is disabled for the H200 comparison because the 32-row physical batch fits in
memory. Its 512-token limit is shared by prompt, source, and response;
NLLB applies its 384-token limit independently to source and target.

Both profiles present each optimizer update as two physical batches of 32
examples. Each physical batch contains four eight-row language-sampling chunks,
so an update still contains eight independently sampled languages. Tokenization
of the next update overlaps GPU work, and generation validation uses stable
length sorting with batches of 32 for NLLB and 16 for MiLMMT. These throughput
changes preserve the sampled examples, update count, effective batch, and
checkpoint-selection policy.

This is a matched-data-exposure comparison, not a parameter- or FLOP-matched
architecture experiment: MiLMMT has about 1B parameters and NLLB about 600M.
Results therefore support claims about these two trained systems under the
same data exposure, not about decoder-only and encoder-decoder models in
isolation.

The recipe is based on the
[MiLMMT model card](https://huggingface.co/xiaomi-research/MiLMMT-46-1B-v1.0),
[GemmaX training code](https://github.com/xiaomi-research/gemmax), and the
[MiLMMT post-training paper](https://arxiv.org/abs/2608.10812). It adapts the
official supervised fine-tuning stage, not the multi-model GRPO stage.

Audit native-tokenizer efficiency on training data before choosing a longer
sequence limit:

```bash
python scripts/tokenizer_audit.py \
  --tokenizer "$MODEL" \
  --input "$PROJECT_DATA/private_no_bible/big_corpus_en_in_domain_hard.csv" \
  --target-lang english \
  --model-family milmmt \
  --direction f2en \
  --max-length 512 \
  --split train \
  --output-json tokenizer_audit_f2en.json \
  --output-csv tokenizer_audit_f2en.csv
```

The audit reports sentence and word fragmentation, unknown tokens,
Formosan-to-target token ratios, sequence-length percentiles, and the number
of examples that would be truncated. Use the fixed `2e-5` comparison profile
for the primary NLLB comparison. Learning-rate sweeps are separate ablations,
not replacements for that run. Use distinct `RUN_STAMP` values and export
`SEED=42`, `SEED=43`, or `SEED=44` for replicated final experiments.

The comparison microbatch targets an H200-class GPU. On smaller cards, keep the
effective batch at 64 by lowering `BATCH_SIZE` and increasing
`GRAD_ACCUM_STEPS` proportionally. `BATCH_SIZE` must remain divisible by
`LANGUAGE_SAMPLING_CHUNK_SIZE`; use a smaller chunk only when the physical batch
is below eight.

## Slurm Submission

The Slurm launchers are portable examples. Configure paths for the target
cluster rather than editing tracked files:

```bash
cd formosan_mt_experiments
export EXP_DIR="$PWD"
export PROJECT_DATA=/shared/formosan_parallel_corpora
export SCRATCH=/scratch/$USER/formosan_mt
export JOBS_DIR="$SCRATCH/jobs"
export MANIFEST_DIR="$SCRATCH/manifests"
```

The data layout is:

```text
$PROJECT_DATA/<corpus-name>/
  big_corpus_en_in_domain_hard.csv
  big_corpus_zh_in_domain_hard.csv
  provenance/mt_build_manifest.json
```

```bash
CORPUS_NAME=public_no_bible \
RUN_STAMP=$(date +%Y%m%d-%H%M%S) \
  slurm/submit_directional_experiment.sh
```

For MiLMMT, add:

```bash
PROFILE="$EXP_DIR/configs/milmmt_1b_experiment.json"
```

For larger NLLB models, set one of:

```bash
PROFILE="$EXP_DIR/configs/nllb_1_3b_experiment.json"
PROFILE="$EXP_DIR/configs/nllb_3_3b_experiment.json"
```

The launcher queues two CPU validators, the profile's model setup, four
trainers (`TRAIN_DIRECTIONS` picks fewer), and a `best/` checkpoint evaluation for each trainer. NLLB has one
train-only SPM setup per target corpus (an 8k Formosan SPM merged into
NLLB, plus every target-side character that NLLB maps to `<unk>` and that
occurs at least `--min-char-frequency` times in training rows; new CJK
characters start from the mean of existing CJK embeddings plus small noise,
curly quotes from the ASCII quote; the manifest records target `<unk>`
sentence counts before and after); MiLMMT has one shared pinned base-model
snapshot. A fixed `RUN_STAMP` is idempotent: active or completed jobs are
reused, while terminal failures are resubmitted. Training resumes only when
corpus, code, profile, and setup hashes match.

Resource defaults can be overridden with `VALIDATE_*`, `SETUP_*`, `TRAIN_*`,
and `EVAL_*` environment variables. The launcher restricts 1.3B to 80GB or
144GB GPUs and 3.3B to 144GB GPUs. Prepared model paths include the recipe ID,
so different sizes cannot reuse or overwrite each other. The Slurm files
assume a `miniconda` module and `formosan_mt` environment; adapt those two
setup lines to the cluster environment when needed.

## Metrics And Checkpoints

Training logs loss, learning rate, gradient norm, throughput, peak CUDA memory,
validation loss, perplexity, chrF++, BLEU, chrF2, TER, exact match, empty-output rate,
output/reference length ratio, and applied metadata-dropout counts. Direction
and language tags are always retained. Dialect tags fall back to `default` for
25% of training presentations. Checkpoint selection uses the default dialect
to match headline inference. Generation metrics include per-language
breakdowns.

Each generation validation atomically updates `resume/` with model, optimizer,
scheduler, scaler, random state, and run-contract hash. Successful training
retains deployable `best/` and `final/` directories. The default Slurm flight
evaluates only the validation-selected `best/` checkpoint with realistic
default metadata. Set `EVAL_CHECKPOINTS="best final"` or
`METADATA_MODES="default,oracle"` only for a specific ablation.

Each validation also keeps a model-only copy in `recent/step-N/` (no optimizer
state), hard-linked from `resume/` so weights are written once. Only the last
`keep_recent_checkpoints` (5 in every profile; `KEEP_RECENT_CHECKPOINTS` in
Slurm, 0 to turn off) are kept; older ones are deleted, and only `step-N`
directories with `recent` metadata are ever pruned. A resumed run re-keeps its
resume step, so a preemption loses none. `save_interval` is separate and still
writes permanent full checkpoints under `checkpoints/`. Each kept checkpoint
holds its own copy of the weights, so budget about five checkpoint sizes of
disk (a few GB each at 600M parameters, about 13 GB at 3.3B in fp32).

To average, pass the kept directories, then evaluate the result as a normal
checkpoint:

```bash
python scripts/average_checkpoints.py RUN/recent/step-* --output RUN/averaged
```

It refuses checkpoints with different run contracts, tokenizer or config
files, averages floating-point weights in float32, and records the sources and
their steps in `experiment_metadata.json`. Choose between `averaged/` and
`best/` on validation only (score both on the validation sample, as training
does), then run the test evaluation once on the chosen one.

## Tuning Decoding On Validation

Choose the length penalty (and optionally MBR) on validation data, then
evaluate test once with the chosen file. `tune_decoding.py` refuses the test
split. It samples validation rows per language with the same seeded rule as
training, tries each `--length-penalties` value (default 0.8 1.0 1.2), scores
each with the direction's headline metric (macro over languages, after
Chinese punctuation restoration), and records seconds per sentence.

```bash
python scripts/tune_decoding.py <same options as evaluate_directional.py, without --output-csv> \
  --output-json tuned_f2en.json --mbr-candidates 8
python scripts/evaluate_directional.py <usual options> --decoding-config tuned_f2en.json
```

With `--mbr-candidates N` (above 1), MBR also runs at the best length penalty.
It takes the N best beams (beam width is raised to N if smaller) and returns the
one with the highest mean chrF2 against the other candidates. That uses the
same beams the decoder already searched, so it is deterministic. MBR costs
about N times the generation time, so check `seconds_per_sentence` before using
it. Tune each direction separately; the file is tied to one direction,
checkpoint, input CSV, and set of fixed decoding options, and evaluation
refuses a mismatch. The report's `decoding` section records the settings and
that they came from validation. Without `--decoding-config`, evaluation is
unchanged. `slurm/tune_decoding.sl` runs the tuning on Slurm
(`LENGTH_PENALTIES="0.8 1.0 1.2"`, `MBR_CANDIDATES=8`).

Predictions are written as soon as generation finishes. Scoring then tokenizes
each sentence once and keeps its chrF++, BLEU, and TER counts, so every slice
and every bootstrap resample is a sum over rows instead of a new scoring pass.
A 1,000-sample bootstrap over a full test set takes seconds.

chrF++ (`CHRF(word_order=2)`) is the headline metric because low-resource MT
work reports it, except for `f2zh`. chrF++ adds word n-grams, and an unspaced
Chinese sentence is about one word, so `f2zh` uses chrF2, which reads character
n-grams only. `headline_metric` in `mt_metrics.py` is the one definition; reports,
comparisons, and model cards follow it. chrF2 is read from the same counts, and
every report keeps all four metrics. Checkpoints are selected on validation chrF2.

NLLB's tokenizer turns full-width punctuation into ASCII, so a Chinese model
cannot output `，？！：；（）…` or `＂` while references keep them.
`restore_chinese_punctuation` in `formosan_mt_inference.py` maps the ASCII marks
back when they touch CJK text and leaves digits, Latin text, and URLs alone.
Validation generation, `evaluate_directional.py`, and `memory_baseline.py` apply
it to every `f2zh` hypothesis before saving and scoring, and the model card
example calls it. Quotes become `＂` because that is what most references use.
Other marks, such as `。` and `「」`, already survive the tokenizer.

Each report contains:

- `global`: all test rows pooled. Large languages dominate this number.
- `macro_by_language`: the unweighted average of the per-language scores.
- `macro_by_source_corpus`: the unweighted average over source corpora with at
  least 30 test segments. Smaller sources stay in `by_source_corpus` but do
  not enter the average.
- `by_language`, `by_source_corpus`, `by_dialect` (`ami/Coastal`), and `by_length_bin`.
- `by_metadata_mode`: the language and dialect scores for `oracle` prompts, which
  name each row's dialect. Present when that mode is evaluated.
- `long_sentences`: the top source-length bin (`033_plus`, over 32 tokens), with
  its segment count and 95% interval.
- `bootstrap_95_ci`: 95% intervals, resampled within each language, for the
  pooled score, the macro average, and every language. The Slurm flight
  requests 1,000 samples; set `BOOTSTRAP_SAMPLES=0` to skip them.

`macro_by_source_corpus` and `long_sentences` carry their own bootstrap
intervals. `bootstrap_predictions.py` fills them, along with `bootstrap_95_ci`,
when a report was scored with zero samples.

Add intervals to an older report without rerunning generation:

```bash
python scripts/bootstrap_predictions.py \
  --predictions "$REPORT/predictions.csv" \
  --metrics "$REPORT/metrics.json"
```

## Retrieval Baseline

Dictionary-style corpora contain many near-duplicate sentences, so retrieval
can look like translation. `scripts/memory_baseline.py` returns the target of
the most similar training pair for every evaluation sentence, restricted to the
same Formosan language. Similarity is character 3/4/5-gram Jaccard over an
inverted index, so a full test set runs on a laptop without a GPU. The output
uses the columns `compare_predictions.py` reads.

```bash
python scripts/memory_baseline.py \
  --input "$PROJECT_DATA/public_no_bible/big_corpus_en_in_domain_hard.csv" \
  --target-lang english \
  --direction f2en \
  --output-csv "$REPORT/predictions_f2en_memory.csv" \
  --output-json "$REPORT/metrics_f2en_memory.json"
```

Run it once per direction. The report gives the headline metric and the other text metrics
per language plus the macro average over languages.

## Comparing Two Systems

Overlapping confidence intervals do not show that two systems are tied, because
both were scored on the same sentences. Use the paired test instead:

```bash
python scripts/compare_predictions.py \
  --baseline "$BASELINE_REPORT/predictions.csv" \
  --system "$SYSTEM_REPORT/predictions.csv" \
  --output-json comparison_f2en.json
```

Both files must come from the same corpus build and direction; mismatched test
rows or references are refused. The report gives the difference in each metric
(system minus baseline), its 95% interval, and a two-sided paired bootstrap
p-value for the pooled corpus, the macro average over languages, the
source-balanced macro average, the long-sentence slice, and each language. Use
it for model-size, model-family, and seed comparisons before claiming one
system is better. The source-balanced average weights each source corpus with
at least 30 test segments equally; the long-sentence slice is the `033_plus`
source-length bin. Both are also scored and labeled like the other scopes.

Each difference in the headline metric (chrF++, or chrF2 for `f2zh`) also gets a size label:

- `noise`: the interval includes 0, or the change is under 1 point.
- `incremental`: the interval excludes 0 and the change is 1 to 3 points.
- `large`: the interval excludes 0 and the change is over 3 points.

The bounds round the chrF differences that matched human rankings in Kocmi et
al. 2024. The script also warns about languages with fewer than 500 segments.

## Human Evaluation

Automatic metrics are not validated for Formosan, so confirm a step change with
a small blind side-by-side check. `human_eval.py export` samples up to 120
segments per direction and language, stratified by source corpus and length
bin, and randomizes the system order on every row:

```bash
python scripts/human_eval.py export \
  --baseline "$BASELINE_REPORT/predictions.csv" \
  --system "$SYSTEM_REPORT/predictions.csv" \
  --output-dir human_eval/f2en \
  --seed 42
```

Both prediction files must come from the same corpus build and direction.
Give annotators `segments.csv` only. It holds the source, reference, outputs A
and B, and empty `preference` and `error_notes` columns. Annotators enter `A`,
`B`, or `tie` under `preference` and can add a short error span note. They
never receive `answer_key.csv`.

Score completed sheets with:

```bash
python scripts/human_eval.py score \
  --segments human_eval/f2en/segments.csv \
  --key human_eval/f2en/answer_key.csv \
  --output-json human_eval/f2en/preferences.json
```

The report gives overall and per-language win, tie, and preference rates, a
95% Wilson interval for the decisive win rate, and a two-sided sign test
p-value. Blank preferences count as unjudged and are excluded from the rates.
Run one session per direction, pair bilingual annotators with the languages
they know, and use at least two annotators per language when possible.

## Component Ownership

| Component | Responsibility |
|---|---|
| `validate_experiment.py` | Independent corpus and leakage gate. |
| `audit_corpus_exposure.py` | Exact TAME-MT exposure reports. |
| `setup_formosan_nllb200.py` | NLLB SentencePiece and embedding setup. |
| `nllb_runtime.py` | NLLB language controls and generation behavior. |
| `setup_milmmt.py` | Pinned MiLMMT snapshot verification. |
| `milmmt_runtime.py` | MiLMMT prompts, causal loss, and generation. |
| `train_directional.py` | Sampling, optimization, validation, and resume. |
| `average_checkpoints.py` | Averages kept checkpoints into one loadable checkpoint. |
| `evaluate_directional.py` | Selected-checkpoint test evaluation. |
| `tune_decoding.py` | Validation-only search over length penalty and MBR. |
| `memory_baseline.py` | Nearest-training-source retrieval baseline. |
| `mt_metrics.py` | Sentence statistics, chrF++, BLEU, chrF2, TER, intervals, and paired tests. |
| `compare_predictions.py` | Paired significance test between two systems. |
| `human_eval.py` | Blind side-by-side sample export and preference scoring. |
| `bootstrap_predictions.py` | Adds intervals to an existing report. |
| `publish_huggingface_models.py` | Audited standalone Hub packages. |
| `slurm/submit_directional_experiment.sh` | Idempotent Slurm DAG. |

Generated data, run manifests, checkpoints, predictions, and reports are
ignored. Store them with the corresponding corpus release or in
access-controlled experiment storage, never in this source repository.

## Verification

From the repository root:

```bash
python scripts/check_public_release.py
pytest -q
ruff check scripts formosan_mt_experiments/scripts tests
python -m compileall -q scripts formosan_mt_experiments/scripts tests
bash -n build_corpora.sh formosan_mt_experiments/slurm/*.sh \
  formosan_mt_experiments/slurm/*.sl
```
