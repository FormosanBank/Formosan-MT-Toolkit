# Public No-Bible Corpus Rebuild

This procedure builds the public corpus pipeline v3 release. Generated XML,
CSVs, paid DeepL caches, and provenance manifests stay under the ignored
`corpus_builds/` directory.

## Prerequisites

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-corpus.txt
cp .env.example .env
```

`GITHUB_TOKEN` is optional for public data and recommended to avoid the low
anonymous API limit. `DEEPL_API_KEY` is required only when `--with-pivot` needs
translations that are not already cached.

The builder accepts a sibling `../FormosanBank` checkout only when its clean
HEAD exactly matches the pinned QC commit. Otherwise it downloads and verifies
the pinned QC source.

The build refuses to start when installed packages differ from
`requirements-corpus.txt`, because cached stages and release checksums are only
comparable within one environment. If an existing virtualenv has drifted:

```bash
pip install --force-reinstall -r requirements-corpus.txt
```

## Full Build

```bash
./build_corpora.sh \
  --corpus-name public_no_bible \
  --public \
  --with-pivot \
  --exclude-bible
```

This refreshes repository heads, reuses valid content-addressed stages, reuses
DeepL responses by content key, and reruns every downstream stage affected by
changed XML or code. DeepL work is planned only for MT-eligible sentence rows;
explicit lexemes, morphemes, and rows below the four-unit length floor do not
require cache entries. Repository and path names never determine eligibility.

Force corpus stages to rerun while still reusing paid DeepL responses:

```bash
./build_corpora.sh \
  --corpus-name public_no_bible \
  --public \
  --with-pivot \
  --exclude-bible \
  --no-stage-cache
```

Use existing downloads and caches without GitHub or DeepL calls:

```bash
./build_corpora.sh \
  --corpus-name public_no_bible \
  --public \
  --with-pivot \
  --exclude-bible \
  --skip-fetch \
  --pivot-skip-translation
```

Do not use `--skip-fetch` when changing acquisition or exclusion policy. It is
appropriate only when the existing build has the intended immutable source
snapshot.

## Split-Only Rebuild

After a split-policy change, rebuild final splits without fetching XML,
rerunning cleaning, or calling DeepL:

```bash
python scripts/local/build_mt_corpus.py \
  --corpus-name public_no_bible \
  --public \
  --exclude-bible \
  --with-pivot \
  --resplit-only \
  --tiers in_domain_hard
```

The source aggregate and pivot manifests must already be complete.

## Performance And Logs

Three language preparation pipelines run concurrently by default. Use
`--language-workers 1` for serial debugging. English and Chinese release
analysis also runs concurrently; use `--analysis-workers 1` when less than 24
GB of memory is available. Normal output contains one progress display plus
stage timing and rule summaries. Full child commands and raw output are written
under `corpus_builds/public_no_bible/logs/`. Add `--verbose` only when live
subprocess output is needed; verbose mode runs stages serially so their output
remains readable.

Raw XML is cached by verified Git blob ID. A full build resolves each public
repository snapshot once and parses each XML blob once before routing it by
language. Content-addressed stage records reuse unchanged language and release
artifacts after checksum verification. Large internal tables use checksummed
Parquet companions and column projection while CSV remains the release format.
Use `--no-stage-cache` only when testing stage implementation changes or
intentionally measuring a cold build.

If GitHub rate limits a run, resume with the existing partial cache and lower
download concurrency:

```bash
./build_corpora.sh \
  --corpus-name public_no_bible \
  --public \
  --with-pivot \
  --exclude-bible \
  --fetch-workers 2 \
  --keep-downloaded
```

## Release Outputs

```text
corpus_builds/public_no_bible/
  mt_build_manifest.json
  pivot_corpora_final/
    big_corpus_en_in_domain_hard.csv
    big_corpus_zh_in_domain_hard.csv
    provenance/
      bundle_manifest.json
      mt_build_manifest.json
```

The provenance directory also contains split validation, TAME-MT exposure,
pivot, source snapshot, standardization, and configuration records. Row counts
and hashes belong in these generated manifests, not in source documentation.

Print per-language size tables from those manifests, or the change against an
earlier build:

```bash
python scripts/local/summarize_build.py corpus_builds/public_no_bible
python scripts/local/summarize_build.py corpus_builds/public_no_bible \
  --compare /backups/public_no_bible_previous --sources
```

Add `--overlap-with` to see how many of another build's human pairs this build
also contains, by language:

```bash
python scripts/local/summarize_build.py corpus_builds/private_no_bible \
  --overlap-with corpus_builds/public_no_bible
```

Each size table lists human pairs, synthetic rows, lexical rows, evaluation-eligible
sentences, and the train, validate, and test sizes. `--sources` adds one row
per source corpus.

The build fails when acquisition is incomplete, row accounting does not
conserve inputs, unresolved pivots remain, evaluation contains lexical-like
rows, language/source split ratios are missed, leakage gates fail, or release
hashes cannot be written. English human pairs use a 70/10/20
train/validation/test split; Chinese human pairs use 85/5/10. Evaluation
requires human sentence references. Synthetic sentences are appended to
training and do not increase evaluation quotas.

## Authorized Nonpublic Sources

The orchestrator can ingest repositories visible to an authorized GitHub
token. Private discovery accepts top-level `Final_XML/` and `XML/` trees. It
does not read the published `Corpora/` tree, so a private build is not
guaranteed to contain every public pair. Those
source snapshots, inventories, corpora, manifests, metrics, and models must
remain outside this repository. Use a separate named build and external
access-controlled storage. Never commit or attach them to a public pull request.
