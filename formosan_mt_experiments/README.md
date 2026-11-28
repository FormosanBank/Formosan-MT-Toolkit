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
- 70/10/20 train/validation/test proportions from deduplicated human English
  pairs and 85/5/10 from deduplicated human Chinese pairs in every language,
  with capacity-aware source-corpus representation;
- human sentence references only in evaluation; synthetic pivots are appended
  to training after the human split;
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

## External Benchmark: Zheng et al. 2024

`scripts/external_benchmarks.py` fetches, converts, audits, and scores the
Formosan-Mandarin test sets released with "Improving Low-Resource Machine
Translation for Formosan Languages Using Bilingual Lexical Resources"
(Findings of ACL 2024). The benchmark covers 16 languages and is
evaluation-only. It is never added to training data.

The upstream repository is pinned at commit
`d2b1f772dec913a26090c84cd3b04823e7f0368d`, but it contains only a README. The
sentence files are in the linked Google Drive folder, which is unversioned and
declares no license. The downloader records the pinned commit, the Drive folder
and file IDs, and every file SHA-256. Review the data terms before using or
redistributing the benchmark. The README table omits Amis; the Drive folder and
the language map include `ami`. `sdq` (Seediq) and `trv` (Truku) both map to the
corpus code `trv`, so converted rows keep `upstream_lang`.

```bash
python scripts/external_benchmarks.py download \
  --output-dir data/external/zheng_2024
python scripts/external_benchmarks.py convert \
  --source-dir data/external/zheng_2024/source \
  --output-dir data/external/zheng_2024/benchmark
python scripts/external_benchmarks.py audit \
  --benchmark-dir data/external/zheng_2024/benchmark \
  --train "$PROJECT_DATA/private_no_bible/big_corpus_zh_in_domain_hard.csv" \
  --output-json reports/zheng_2024_exposure.json
python scripts/external_benchmarks.py score \
  --predictions reports/zheng_2024_f2zh_predictions.csv \
  --exposure reports/zheng_2024_exposure.json \
  --output-json reports/zheng_2024_f2zh_scores.json
```

`convert` writes `zheng2024_f2zh.csv` and `zheng2024_zh2f.csv`. Each row has
`row_id`, `lang_code`, `upstream_lang`, `direction`, `split`, `src`, `ref`,
`dialect`, and `source_corpus`. A predictions file adds `hyp_default` or `hyp`
and keeps the same `row_id`, `lang_code`, `direction`, `src`, and `ref` values.

`audit` measures exact and near-duplicate exposure against the training rows of
one corpus CSV in both directions. Reports give per-language counts at 0.95,
0.85, and 0.70 plus the row IDs with no exposure. `score` reports chrF++ and
BLEU on the full benchmark and on the unexposed subset. `f2zh` uses the
sacreBLEU `zh` tokenizer; `zh2f` uses `13a`.

## Profiles

Three pinned profiles use the same NLLB corpus, tokenizer, sampling,
validation, and generation contracts:

| Profile | Official base | Microbatch / accumulation | Default GPU constraint |
|---|---|---:|---|
| `default_experiment.json` | distilled 600M | 32 / 2 | 40GB, 80GB, or 144GB |
| `nllb_1_3b_experiment.json` | 1.3B | 16 / 4 | 80GB or 144GB |
| `nllb_3_3b_experiment.json` | 3.3B | 8 / 8 | 144GB |

All three use 300,000 maximum updates, effective batch 64, 384-token source
and target limits, learning rate `2e-5`, and validation chrF2 checkpoint
selection. The larger profiles enable gradient checkpointing. The 3.3B
checkpoint is the official model commonly shortened to "NLLB 3B."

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
trainers, and a `best/` checkpoint evaluation for each trainer. NLLB has one
train-only SPM setup per target corpus; MiLMMT has one shared pinned base-model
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

Predictions are written as soon as generation finishes. Scoring then tokenizes
each sentence once and keeps its chrF++, BLEU, and TER counts, so every slice
and every bootstrap resample is a sum over rows instead of a new scoring pass.
A 1,000-sample bootstrap over a full test set takes seconds.

chrF++ (`CHRF(word_order=2)`) is the headline metric because low-resource MT
work reports it. chrF2 is read from the same counts. Checkpoints are still
selected on validation chrF2.

Each report contains:

- `global`: all test rows pooled. Large languages dominate this number.
- `macro_by_language`: the unweighted average of the per-language scores.
- `macro_by_source_corpus`: the unweighted average over source corpora with at
  least 30 test segments. Smaller sources stay in `by_source_corpus` but do
  not enter the average.
- `by_language`, `by_source_corpus`, `by_dialect`, and `by_length_bin`.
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

Run it once per direction. The report gives chrF++ and the other text metrics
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

Each chrF++ difference also gets a size label:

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
| `evaluate_directional.py` | Selected-checkpoint test evaluation. |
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
