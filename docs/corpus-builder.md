# Corpus builder

Status: **v1 implemented** (local/git/hf sources, determinism, licence gate,
secret scan, exact and MinHash near-dedupe, byte and 32k BPE tokenizers, u16
shards, split, manifest, verify/stats/sample). Specification:
`dataset-formats.md` defines what a sample looks like; this defines how
licensed sources become reproducible tokenized shards. The per-source records
are in `source-index.md`.

## Shape

```
source-index row → acquire → scan → filter → dedupe → render → tokenize → pack
                 → shard → split → manifest → gate
```

Each stage records what it removed and why. A stage that cannot report its
drop count is not allowed to run silently.

## Stages

| stage | does | records |
|---|---|---|
| **acquire** | fetch a pinned revision (dataset commit, repo hash, snapshot date#hash); never `main` | source id, revision, bytes, sha256 |
| **licence** | per-file or per-source allowlist from `model-licensing.md`; unknown = drop | licence, spdx per file, dropped count |
| **scan** | secrets (keys, tokens, credentials), PII patterns, binary/minified/generated files | patterns hit, files dropped |
| **filter** | language ID, length bounds, quality score where the source defines one | thresholds, drop counts per reason |
| **dedupe** | exact hash, then MinHash/SimHash near-duplicates; per-source and cross-source | duplicate rate, kept count |
| **render** | chat template for SFT; raw text for pretraining; tool calls and results for tool data | template id + hash |
| **tokenize** | the frozen tokenizer (`tokenizer.md`); no normalisation | tokenizer id, version, sha256 |
| **pack** | windows of `seq_len`; documents never share a window for eval; allow packing for training with a document-boundary token | window count, boundary policy |
| **shard** | `u16` token ids (32k vocab fits), little-endian, with a document index | shard size, count, sha256 |
| **split** | train/val/held-out **by source and by hash**, not by random line | split rule, counts |
| **manifest** | one JSON: sources, revisions, licences, hashes, filters, counts, tokenizer, seed, builder version | the reproducibility contract |

## Determinism

- Files are sorted by `(source id, relative path, sha256)` before sampling; no
  filesystem order, no clock.
- The sample is a seeded function of that order; the seed is in the manifest.
- Two builds from the same manifest must produce the **same shard hashes**.
  A rebuild that differs is a bug, not a new corpus.
- The builder version (`ferrisres` commit) is recorded; a tokenizer or filter
  change is a new corpus version, never a silent overwrite.

## Layout

```
corpus/<name>/<version>/
  shards/train-00000.bin
  shards/val-00000.bin
  shards/heldout-00000.bin
  index.json              document offsets per shard
  manifest.json           the contract above
  stats.json              tokens, docs, drop counts, licence mix, language mix
  SHA256SUMS
```

`heldout/` is written once and never read by the trainer. The builder refuses to
write a training shard that contains a held-out document hash.

## Storage

| tokens | u16 shard | note |
|---:|---:|---|
| 100M | 200 MB | a smoke / SFT set |
| 2B | 4 GB | the first real pretraining corpus |
| 10B | 20 GB | beyond Kaggle's comfortable dataset size |

`u16` halves the I/O versus `u32` and the 32k vocab fits exactly. If a future
tokenizer exceeds 65k, the format version changes, not the existing shards.

## Commands

```
ferrisres corpus build --plan corpus.yaml --out corpus/frs-pretrain/0.1.0 --seed 42
ferrisres corpus verify corpus/frs-pretrain/0.1.0
ferrisres corpus stats  corpus/frs-pretrain/0.1.0 --json
ferrisres corpus sample corpus/frs-pretrain/0.1.0 --n 20 --decode
```

`build` is resumable per stage and writes a stage journal, so a killed fetch does
not repeat a completed dedupe. `verify` re-hashes every shard and checks the
manifest; it is the gate a Kaggle dataset runs before training.

## Gates

| gate | pass |
|---|---|
| licence coverage | 100% of rows have a recorded licence; unknown dropped and counted |
| secret scan | zero findings in the output; the scan report is in the manifest |
| eval isolation | zero held-out hashes in any training shard |
| round trip | a random sample from each shard decodes to the source text |
| windows | no window crosses a document boundary in eval; training packing is explicit |
| determinism | a rebuild produces identical shard hashes |
| tokenizer | the hash matches the model config; a mismatch refuses the build |
| stats | tokens, docs, language and licence mix, and every drop reason are reported |

## Plan file

The plan is JSON:

```json
{
  "name": "frs-pretrain",
  "version": "0.1.0",
  "seq_len": 8192,
  "seed": 42,
  "tokenizer": {"kind": "bpe", "path": "artifacts/frs-tokenizer-32k/0.1.0/tokenizer.json"},
  "filters": {
    "min_publication_year": 1800,
    "max_non_ascii_ratio": 0.2,
    "join_hyphenated_linebreaks": true,
    "unwrap_hard_wrapped_lines": true
  },
  "near_dedupe": {"enabled": true, "shingle_size": 5, "bands": 16, "rows": 4},
  "sources": [
    {"id": "en-public-domain", "kind": "hf", "path": "https://huggingface.co/datasets/example/pd",
     "licence": "PD", "revision": "snapshot-abc123", "files": [{"path": "rows.jsonl", "sha256": "…"}]},
    {"id": "code-rust-lang", "path": "/data/rust-lang", "licence": "MIT OR Apache-2.0",
     "revision": "abc123", "weight": 1.0}
  ],
  "split": {"val": 0.01, "heldout": 0.02}
}
```

Every `filters` and `near_dedupe` field is optional; a plan without them keeps
v1 behaviour apart from near-dedupe, which is on by default.

## Document filters and transforms

Each JSONL row is one document: its `text` field plus, when present, a
`publication_date` string (`"1875"` or `"1875-06-01"`). The leading year is
carried with the document; a date without a leading year is unknown. Raw text
files have no publication year.

| field | default | effect |
|---|---|---|
| `min_publication_year` | unset | drop a document whose year is known and below the threshold; an unknown year is kept |
| `max_non_ascii_ratio` | unset | drop a document whose share of non-ASCII characters is **above** the value (OCR noise, Fraktur); 0–1 |
| `join_hyphenated_linebreaks` | `false` | `-\n` (or `-\r\n`) between word fragments is removed: `Thor-\nn` → `Thorn` |
| `unwrap_hard_wrapped_lines` | `false` | a single newline inside a paragraph becomes a space; a blank line is a paragraph boundary and is never joined across |

Transforms run first (hyphenation, then unwrapping), then the filters, then the
secret scan and dedupe. Every drop is counted by reason in the manifest
`drop_reasons` and in `stats.json`: `publication_year`, `non_ascii_ratio`,
`near_duplicate` (alongside `secret`, `duplicate`, `empty`, `invalid_utf8`,
`jsonl_invalid`, `jsonl_missing_text`).

## Near-dedupe

After exact sha256 dedupe, each surviving document is reduced to word
`shingle_size`-shingles (byte shingles when it has fewer words), hashed into a
MinHash signature of `bands × rows` permutations seeded from the plan `seed`,
and indexed by LSH bands. A document that shares a band bucket with an earlier
document is a near-duplicate: the first occurrence in source order is kept and
the later one is dropped as `near_duplicate`. Defaults are 5-word shingles and
16 bands × 4 rows (64 permutations); `"near_dedupe": {"enabled": false}` turns
the stage off. The settings used are recorded in the manifest `filters` record.

The plan references `source-index.md` ids; it does not repeat licences or URLs.

## What it does not do

- Fetch a gated source without credentials the operator supplies.
- Redact PII in arbitrary code; the scanner reports and drops, it does not edit.
- Decide a licence question; an unresolved row stops the build.
- Train a tokenizer (`tokenizer.md` owns that).
- Replace the eval runner; it only guarantees the held-out set is untouched.

## Why this is the next gate

Every later step assumes a corpus that is licensed, deduplicated, tokenised with
the shipping tokenizer, split without contamination, and reproducible by hash.
Without it, a training run cannot be repeated, a licence cannot be defended, and
a contamination claim cannot be checked. It is also the natural Kaggle dataset
artefact: the notebook attaches the shards the builder produced, not a checkout
of scraped text.
