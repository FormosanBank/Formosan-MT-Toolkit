# Pipeline Architecture

## Supported Workflow

`scripts/local/build_mt_corpus.py` is the single orchestration boundary. The
top-level `build_corpora.sh` only selects the repository virtualenv and forwards
arguments. Individual stage scripts remain callable for debugging, but a
production corpus should come from the orchestrator so paths, cleanup, pivot
cache reuse, hard splitting, validation, and checksummed manifests stay
consistent.

The active code is organized by responsibility:

| Boundary | Owner |
|---|---|
| CLI and build contract | `build_cli.py`, `build_context.py` |
| Readable subprocess output | `build_output.py` |
| Immutable GitHub discovery and fetch | `github_snapshot.py`, `fetch_xml.py` |
| Pinned QC and source-tier inventory | `qc_checkout.py`, `qc_inventory.py`, `clean_xml.py` |
| Model-facing standardization | `mt_standardization.py`, `standardize_mt_corpus.py` |
| Provenance loading and row extraction | `extraction_inventory.py`, `make_corpus.py` |
| Row quality policy | `corpus_quality.py`, `filter_split_corpus.py` |
| Pivot policy, cache, provider, and output | `pivot_corpus.py`, `pivot_cache.py`, `pivot_deepl.py`, `pivot_output.py` |
| Text length units | `scripts/shared/text_units.py` |
| Hard split allocation and similarity | `split_allocation.py`, `split_similarity.py`, `build_experiment_splits.py` |
| Independent release gates | `validation_policy.py`, `validation_similarity.py`, `validate_experiment.py` |
| Final artifact and provenance bundle | `build_release.py` |

Policy stays in versioned configuration and the narrow quality or allocation
modules. Orchestration modules pass explicit commands and artifacts between
stages; they do not duplicate text-cleaning, split, or model behavior.

### 1. Acquisition

`fetch_xml.py` enumerates repositories visible through GitHub, resolves each
branch to a commit, rejects truncated trees, and verifies every downloaded blob
against its Git object ID. Repository, tree, download, checksum, and parse
failures make the fetch manifest incomplete. Public mode restricts input to
`Corpora/**/XML`. Private mode scans both top-level `Final_XML/` and `XML/`
trees in every eligible repository visible to the token.

Private mode does not read the published `Corpora/` tree. A private build is
every development repository, not the public corpus plus additions. Where a
development repository and its published copy differ, the private build has
the development version, and a corpus published without a development
repository is absent from it. Reading both trees would give one sentence two
source names and two competing versions, so the two are reconciled upstream
in FormosanBank rather than merged here.

One build resolves large repository sets with paginated GraphQL, then downloads,
parses, and classifies each XML blob once for all requested Formosan languages.
Per-language inventories retain independent exclusion and mismatch accounting.
Raw bytes are cached by Git blob ID, never by path or modification time.
The root `TEXT/@xml:lang` value is the only source-language authority. File
names, directory names, repository names, and requested output filters never
determine a file's language. Each `TRANSL/@xml:lang` value is likewise the only
target-language authority for that translation.

`--exclude-bible` excludes one exact repository/corpus root:
`Formosan-Taiwan-Bible-Society-Bibles`. It is not a fuzzy path-name filter.

### 2. Source Selection And Structural QC

`clean_xml.py` verifies the fetched snapshot, creates a separate
`prepared_<lang>` copy, and uses one commit-pinned FormosanBank QC snapshot.
The downloaded XML remains byte-for-byte immutable. For every S/W/M unit it
selects a nonempty supplied `kindOf="standard"` tier first, then a nonempty
original, then one nonempty untyped `FORM`. Existing standards are never
replaced. Missing tiers are completed only in the prepared copy. Hard XML and
text validators report findings without making semantic text decisions.

Before validation, the toolkit invokes the pinned FormosanBank dialect utility
to complete missing `TEXT/@dialect` values. It also applies a narrow MT repair
policy: punctuation-only text outside typed XML fields is removed, and
unreferenced duplicate IDs are deterministically disambiguated. XML units,
transcription tiers, and audio metadata are never deleted to satisfy MT
validation, with one exception: a unit whose source text cannot be identified
is quarantined. That means duplicate `original`, `standard`, or untyped FORM
tiers, no identifiable original FORM, or substantive text outside typed
fields. The unit and its nested units are removed from the prepared copy only.
Each removal is counted by rule, and the unit's text (up to 200 characters) and
transform ID are recorded. FORMs marked `ver="alt"` are variants and never
count as tiers. Boundary whitespace in direct-text `FORM` elements is stripped
without altering internal spacing. Parentheses and slashes
in W/M forms are preserved because they may encode valid morphological or
lexical notation; the QC layer reports them only as review diagnostics.
Empty selected source tiers are recorded and skipped during standardization.
Null/elision and annotation notation remain in XML and are handled by the
separate MT standardizer rather than by structural QC.
Forbidden zero-width characters are removed under `V131`. Validator findings,
including invalid audio spans, are logged without rewriting the source record
or aborting corpus construction. Referenced duplicate IDs remain hard
structural failures. All repairs are written to
`_qc_repair_inventory.jsonl`, and validator findings are stored beside the
cleaned XML rather than in the shared QC checkout.

Pinned QC subprocess output is captured under `_qc_logs/`. The orchestrator is
the only writer to the normal terminal: concurrent child output goes to
build-local stage logs, while one parent progress bar and manifest-backed
summaries report repaired XML units, standardization outcomes, validator
finding totals, and pair-filtering rules. `--verbose` streams raw child output
serially for debugging. Every normalization, rejection, quarantine, and
deduplication count remains stored in its corresponding manifest and filter
report.

Before QC, every S/W/M element receives a temporary transform ID. After QC the
temporary attribute is removed and a sidecar records whether the standard was
provided or derived, original/standard hashes before QC, the final standard
hash, source and final XML IDs, removal disposition, and stable final element
locator. `_qc_transform_inventory.jsonl` records one source-selection outcome
for every unit, including untranscribed audio and unclear source text.

### 3. MT Standardization

`standardize_mt_corpus.py` consumes the source-selection ledger and applies
`config/mt_standardization.json`. This transformation never writes model text
back to XML. It emits one `_mt_standard_inventory.jsonl` record per source
unit with raw original, selected source standard, model standard, ordered
rules, confidence, disposition, evaluation eligibility, profile ID/hash, and
text hashes. Rules are NFC-based, source-aware, unit-aware, deterministic, and
idempotence checked. Unresolved notation is quarantined; unclear or empty
source units are ineligible; ambiguous canonicalization is train-only unless a
reviewed source override explicitly permits evaluation.

### 4. Extraction

`make_corpus.py` refuses XML not accounted for by the immutable fetch
inventory, verifies fetch/QC/MT-standard sidecar hashes, and extracts only
accepted `formosan_mt_standard` records. `formosan_sentence` is an exact alias
for that field, while archival original and source-standard values remain
separate. Stable row IDs include the XML element index, so
files with missing or repeated XML IDs remain traceable. Rows retain raw
original, post-QC standard, repository commit, QC commit, dialect, structural
type, target metadata, and transform hashes.

English and Chinese outputs are collected in one XML traversal. Each target
still receives its own ordered CSV, counters, file inventory, and extraction
manifest. With `--include-form-variants`, the traversal also emits one extra
pair per `ver=alt` FORM variant of the selected standard or original tier. Each
variant row records the base row in `variant_of`, carries the same translation,
and is marked evaluation-ineligible. The same traversal records standard-tier
sentences with no Chinese or English translation into an unfiltered
`monolingual_<lang>` CSV with pair provenance. After the hard split, `export_monolingual.py` applies the
Formosan-side quality rules, deduplicates the text, removes any sentence whose
normalized text appears in validation or test, and writes the release file and
per-language counts. Sentence-internal `<W>` elements are interlinear annotations rather
than independent translation pairs and are counted but not extracted. A `<W>`
may become a train-only lexeme only when it has no `S`, `W`, or `M` ancestor.
Every emitted row records this decision in `xml_unit_context`; structurally
ambiguous word units continue to filtering and are quarantined there.

### 5. MT Filtering

`filter_split_corpus.py` performs conservative NFC, control-character,
HTML-entity, and whitespace normalization. Kangxi radicals, CJK radical
supplements, and CJK compatibility ideographs are replaced by their NFKC
equivalents and counted as `fold_cjk_radicals`. It does not run English Moses
rules on Formosan/Chinese, NFKC any other model text, or delete parenthetical
spans.
Language/script, redaction, identity, markup, repetition, and fertility checks
quarantine or reject questionable rows. High-confidence alignment failures,
such as a long Formosan sentence paired with a two- or three-unit heading or
translation fragment, are quarantined before pivoting or splitting. Long
explanatory targets paired with very short Formosan text are retained for
training but marked evaluation-ineligible. Short unpunctuated English
fragments and lexical-looking sentence records are also retained only for
training rather than being treated as clean sentence references. This includes
long word-to-gloss lists stored in `<S>` records. Prompt labels, mixed-script
English, copied Formosan clauses before Chinese translations, malformed `=`
analyses, and explicit grammatical commentary are quarantined. Targets
explicitly marked as `gloss` or `interlinear-gloss` are rejected. Unlabelled
English targets are
quarantined when recognized or mixed-case grammatical codes occur in
interlinear separators, or when a target contains a long gloss-style hyphen
chain. Chinese morpheme-by-morpheme targets using ASCII gloss boundaries are
handled the same way. Ordinary parenthetical text, normal hyphenation,
acronyms, literal translations, and free translations are preserved for
sentences. Standalone lexical targets receive stricter checks:
recognized grammatical codes and morphological boundaries are quarantined as
glosses, while unresolved hyphen or slash notation is quarantined as an
ambiguous lexical translation. Natural dictionary words and definitions are
retained as train-only data. Exact pairs are deduplicated,
and every input row is conserved as accepted, rejected, quarantined, or
deduplicated in a ledger. This stage never assigns data splits.

### 6. Aggregation And Pivoting

The orchestrator combines all pairwise rows while retaining provenance and
`row_type`. `scripts/local/pivot.py` fills missing English or
Chinese targets, rotates all configured DeepL keys, batches within API limits,
backs off on transient errors, and writes each successful response immediately
to a content-keyed JSONL cache. Rebuilds read shared and build-local caches
before spending quota.

Only structurally typed, MT-eligible sentence rows enter pivoting. Provenance
paths never determine eligibility. Explicit lexemes and morphemes, ambiguous
standards, gloss targets, and rows below the four-unit Formosan or pivot-source
floor are excluded before cache lookup or billing. Existing cache entries
remain reusable but are joined only for rows that still satisfy this policy.

Pivot rows retain provider, direction, source text, origin, cache key, detected
language, and inherited XML provenance. Responses pass the same script,
identity, repetition, placeholder, and fertility checks as human rows.
Unresolved candidates, invalid cache records, row errors, quota exhaustion, or
a stop reason prevent output promotion and return a nonzero status.

Large aggregate CSVs are written through same-filesystem temporary files and
promoted atomically. A conservative free-space check runs before dataframes are
loaded, so a low-disk build fails without leaving a truncated release file or
touching DeepL caches. Final hard-split CSVs are hard-linked into the release
directory when supported, avoiding a second physical copy while preserving
both expected paths.

### 7. Hard Splitting

`formosan_mt_experiments/scripts/build_experiment_splits.py` ignores legacy
pairwise split labels and builds the model-facing split. It:

1. deduplicates canonical source-target pairs;
2. locks lexical, morpheme, ambiguous-normalization, MT-ineligible, and
   lexical-like rows out of evaluation;
3. splits deduplicated human pairs by language: English uses 70/10/20 and
   Chinese uses 85/5/10 train/validation/test, with evaluation filled only by
   eligible human sentences;
4. appends every retained synthetic pivot row to training and balances
   evaluation across human source corpora where indivisible leakage groups
   permit;
5. draws evaluation rows as a seeded uniform sample of the eligible sentences
   in each language and source corpus, so validation, test, and the eligible
   sentences left in training share one length and content distribution;
   FORM variant rows follow their base row: they stay in training only when the
   base row is in training, and are excluded otherwise;
6. keeps exact and one-edit variants together, then removes held-out candidates
   at or above 0.95 character 3/4/5-gram Jaccard
   conflicts, blocks their full current similarity neighborhood, then refills
   evaluation from clean candidates; target overlap is conditioned by Formosan
   language, and no training rows are discarded to create the benchmark;
7. fails if a language misses its target or a source misses its declared
   capacity-aware tolerance.

Eligibility alone decides which rows may be held out. The sample order is a
hash of the split seed, the language, and the normalized sentence pair. It is
reproducible, does not depend on row order or on which repository supplied the
pair, and does not reshuffle when the similarity gates block a candidate. A
pair therefore tends to stay on the same side of the split when a corpus is
rebuilt with new data, and between the public and private corpora. Single-row leakage groups fill each quota exactly; a larger group
moves as a unit and is used only when single rows cannot reach the quota.

`--tiers in_domain_hard,heldout_source` adds an optional evaluation tier. For
each language it withholds whole `source_corpus` roots chosen from metadata
counts: a source qualifies when it has at least 100 human sentence pairs and at
most 15% of the language total, and qualifying sources are taken in a seeded
order until the withheld total reaches the language test ratio. Withheld
sources leave train and validation; their eligible human sentences become the
tier's test set. A withheld test row that near-duplicates a validation row is
excluded, and a training row that near-duplicates a withheld test row is
excluded with its leakage group. A sentence with an exact or one-edit copy in
another source is never used as test. The tier does not run
the TAME-MT exposure audit, and training does not accept its validation report
yet. A language with no qualifying source is
recorded as skipped. The tier writes its own CSV and report, and
`report_all_tiers.json` records the chosen sources. The default `--tiers`
value is unchanged, so existing output is byte-identical.

`config/corpus_pipeline.json` is the canonical split policy. Corpus builds,
independent validation, and model profiles load the same values; profile drift
fails before training.

The ratio denominator is every deduplicated human pair in each language.
Evaluation uses at most 90% of a language's eligible sentences, so some clean
sentences always stay in training. When the ratio targets need more, test and
validation shrink together and keep their proportion. The split report marks
that language `evaluation_capped`, and the split log names it. A cut to less
than half of the target stops the build. Both limits are set in
`config/corpus_pipeline.json` (`max_eval_share_of_eligible` and
`min_capped_share_of_target`), and the validator and model profiles must match
them. English reserves 20% for test and 10% for validation. Chinese reserves 10% for
test and 5% for validation. Evaluation is populated only with eligible human
sentences. Synthetic rows do not change those quotas and are added to training
afterward, so final augmented-corpus percentages are intentionally more
train-heavy. Source-corpus targets follow the human-source distribution and are
constrained by each source's eligible capacity; unfillable shares are
redistributed within the language. Every source then divides its evaluation
rows between validation and test in the same proportion, so the two splits
have one source mix even when a source cannot meet its share.
Document overlap is reported as a diagnostic because some source corpora
serialize thousands of unrelated rows in one XML file; treating that file as an
indivisible split unit would recreate the source imbalance this stage prevents.

Eligibility is row-based. Repository and path names do not classify row type or
quality. A structurally typed sentence may enter evaluation when it passes MT
standardization, language, escaping, delimiter, gloss, alignment, and
compact-sentence gates.
Each side must contain at least two information-bearing units. The pair must
contain at least six units in total, or five when both sides have terminal
sentence punctuation. A unit is a whitespace-delimited token with a letter,
number, or mark, or one Han character in Chinese; punctuation is never a unit.
`text_units.py` holds that one definition, and the filter, the pivot floor,
the splitter, the validator, and the evaluation length bins all use it. Text is
counted as written, without Unicode compatibility folding. Rows with
at most two Formosan units and at most three target units remain train-only,
even when punctuated. Longer compact questions and clauses may enter
evaluation. Explicit lexemes, morphemes, and explanatory definition rows
remain train-only. Clear extreme length misalignments and embedded missing
markers are rejected.
Provenance notes,
translation commentary, and unaligned numbered multi-sense references are
quarantined before aggregation and cannot be sent through the pivot stage.
Pairs with more than 384 information-bearing units on either side are also
quarantined because they are likely to exceed or be heavily truncated by the
current model input contract.

`source_corpus` records the exact public corpus root or private repository used
to keep human evaluation reasonably representative of real source corpora. It
is audit metadata only. It is never a model tag and never changes training-row
sampling probability.

### 8. Independent Validation

`validate_experiment.py` independently verifies the MT-standard profile and
alias contract, then recomputes provenance, split ratios,
document overlap, normalized/skeleton overlap, one-edit conflicts, exact
character n-gram conflicts, lexical eligibility, and per-source split ratios
from the emitted CSV. It requires sentence-level MT-standard evaluation rows.

It also checks that validation resembles test. Within each language it
compares mean pair length between the two splits and fails when they differ by
more than 0.2 pooled standard deviations at more than four standard errors.
Checkpoints are selected on validation and reported on test, so the two must
come from one distribution.

`audit_corpus_exposure.py` then runs TAME-MT 0.2.2 with exact native retrieval
in both MT directions. It reports SourceExposure, TargetExposure,
PairLeakTopK, exact overlap, and translation-memory baselines by split and
language. Retrieval is conditioned on `lang_code`, matching the explicit
language-control tag used by each multilingual model. It therefore rejects
within-language exposure; cross-language reuse remains a separate diagnostic
in independent split validation. Exact overlap and exposure at 0.95 must be
zero; 0.70 and 0.85 remain diagnostics. Exposure is evidence of similarity
risk, not proof of memorization.

The splitter also writes a checksum-bound Parquet companion containing its
normalized keys, skeletons, token counts, exact source corpora, and document
keys.
Validation and TAME-MT verify the canonical CSV hash before using it. Release
and training files remain CSV, and validation still recomputes leakage keys.

## Incremental Execution

Language preparation and corpus-wide release stages are content-addressed. A
cache hit requires matching input, repository/blob, QC revision, profile,
configuration, and script hashes, the same Python version, and the same
installed versions of the pinned packages. Every cached output is SHA-256
verified; missing or edited artifacts rerun the affected stage and any
downstream stage whose key changes.

A production build starts only when the installed packages equal
`requirements-corpus.txt`. A missing package, another version, or an editable
checkout of a pinned package stops the build before any stage runs, and the
message lists each difference. `--allow-environment-drift` is a diagnostic
override; the manifest records the pinned and installed version of every
package either way.

Acquisition refreshes repository heads unless explicitly skipped or reused.
Three language pipelines run concurrently by default. `--language-workers 1`
disables that concurrency. English and Chinese split, validation, and exposure
jobs run concurrently by default; use `--analysis-workers 1` on a machine with
less than 24 GB of available memory. Concurrency is bounded at both levels so
the pipeline does not multiply large dataframe workloads without an explicit
operator choice.

Canonical release artifacts remain CSV. Checksum-bound Parquet companions are
internal read caches and support column projection, so split policy and
validation do not repeatedly parse provenance columns they do not use. The
splitter materializes full provenance only after assignments are final. The
independent validator uses an exact candidate-side similarity join instead of
holding a second full Python n-gram index in memory.

Extraction streams accepted rows into same-filesystem temporary CSVs and
promotes them only after every XML file and provenance inventory passes.
Aggregate, pivot, split, and manifest writes use the same atomic promotion
rule. Interrupted work can leave logs or caches, but it cannot replace a
completed corpus with a partial file.

The hash index reuses a digest only while file identity and metadata still
match, including across hard links. Any uncertainty falls back to SHA-256.
`--no-stage-cache` forces a cold rebuild without weakening QC, split,
validation, or exposure gates.

### 9. NLLB Training

`setup_tokenizer_sweep.py` and `setup_formosan_nllb200.py` learn the auxiliary
8k SPM from V3 MT-standard Formosan training text only. Explicit profiles pin
the NLLB-200 distilled 600M, 1.3B, or 3.3B base revision. Setup directories are
recipe-specific, so model sizes cannot collide. Setup realigns every shared
embedding by token identity after the SentencePiece ID shift, initializes new
pieces from old subpieces, seeds new Formosan language IDs, adds
direction/language and train-derived dialect tags, and hashes every setup
artifact.

`train_directional.py` verifies the corpus, independent validation, setup,
profile, and file hashes before training. It trains one direction per
checkpoint with language-temperature sampling (`p(language)` proportional to
`training_rows^0.5`). Inside each selected language, explicit sentence rows
have sampling weight `1.0`; standalone lexeme and morpheme rows have weight
`0.25`. It applies 25% dialect-tag dropout, performs fixed human per-language
generation validation, selects best by chrF2, supports early stopping, and
binds every resume/checkpoint to an immutable run contract. Source paths,
repository names, and inferred domains do not affect model inputs or sampling
weights.

`evaluate_directional.py` evaluates the entire human test split. Default
dialect tags are the headline score; oracle dialect tags are a separate
diagnostic. Reports lead with chrF++ (chrF2 for `f2zh`) and include BLEU, chrF2, TER, sacreBLEU signatures,
exact/empty/length diagnostics, and language/source/dialect/length slices.
They give the pooled score and the macro average over languages, each with a
language-stratified bootstrap confidence interval. A source-balanced macro over
corpora with at least 30 test segments uses source-stratified intervals, and a
long-sentence summary covers the top source-length bin.

`mt_metrics.py` extracts per-sentence sufficient statistics once per
hypothesis set. Slices, resamples, and `compare_predictions.py`, the paired
significance test between two systems on the same test rows, all sum those
statistics instead of rescoring text.

`nllb_runtime.py` owns NLLB tokenizer state, language controls, decoder start,
and target selection. Every setup, run, checkpoint, and evaluation contract
records the exact MT-standard profile ID and SHA-256. Published Formosan-source
models include the same normalizer and profile used during corpus construction.

## Data Products

| Product | Lifetime | Versioned |
|---|---|---|
| Downloaded XML, prepared XML, and raw/filtered rebuild CSVs | Regenerable | No |
| DeepL JSONL response caches | Expensive source artifact | No; checksum and back up |
| Named final no-Bible corpora | Current experiment input | No; manifest/checksum yes |
| Split/validation/exposure reports | Current provenance | Packaged beside final corpus |
| Tokenizers, checkpoints, predictions | Cluster experiment output | No |
| Experiment configuration and job graph | Reproducibility record | Yes |

`pivot_corpora_final/provenance/bundle_manifest.json` is the portable training
contract. Historical model implementations and generated formats remain in Git
history rather than the active tree.
