# Dataset card — `sectionme/ferrisres-common-pile-packed`

Card version 1, 2026-12-12. Describes **version 1** of the dataset
(`currentVersionNumber: 1`, last updated 2026-12-11T18:08:45Z).

## Identity

| field | value |
|---|---|
| Kaggle id | `sectionme/ferrisres-common-pile-packed` |
| title | FerrisRes Common Pile packed 32k |
| visibility | private |
| version described | **1** |
| total bytes (API) | 199,208,955 |
| tokenizer | `frs-tokenizer-32k` 0.2.0, sha256 `1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424` |
| format | u16 little-endian token ids, packed at sequence length 4,096 |
| seed | 20261211 |

## Source and construction

Built by `scripts/agentic_corpus/sample_common_pile.py` from a
**604,613,580-byte** text sample of the Common Pile drive (revision
`common-pile 2026-12-02`), then packed by the `ferrisres-corpus` builder 0.2.12.
The sample budget is 11 subsets; exact dedup runs before packing.

`sample-report.json` reports 11 sampled subsets. `manifest.json` reports
`files_seen: 11` and `documents: 7`, with `files_kept: 0` for four subsets:
`stackv2_edu`, `pes2o`, `oercommons` and `pressbooks`. Those four were dropped by
the secret scan (`drop_reasons: {"secret": 4}`, 467 findings, 4 documents
dropped), not by licence review. The shipped shard therefore contains 7 source
files.

## Contents

`manifest.json` is authoritative for the shard's composition:

| source | tokens | licence |
|---|---:|---|
| arxiv | 24,154,112 | CC-BY / CC-BY-SA / CC0 / public domain, per document |
| caselaw | 18,444,288 | public domain |
| ubuntu_irc | 16,207,872 | public domain |
| gutenberg | 14,741,504 | public domain |
| regulations | 9,658,368 | public domain (US Government) |
| pre_1929_books | 9,216,000 | public domain |
| libretexts | 7,172,096 | CC-BY / CC-BY-SA / GFDL / public domain |
| **total** | **99,594,240** | |

`stats.json` reports 7 documents, one language bucket (`unknown`), and a licence
mix of public-domain and CC-BY/CC-BY-SA/GFDL sources. "Documents" here means
7 concatenated source files; it is not a count of books or articles.

Sample-level licence tallies (document counts, pre-dedup) are in
`sample-report.json`; for example `stackv2_edu` had 41,506 MIT, 11,176
Apache-2.0, 1,730 BSD-3-Clause and 346 `unknown` documents, and `arxiv` had 925
CC-BY-3.0, 31 CC-BY-4.0, 7 CC-BY-SA-4.0, 1 CC0 and 403 public-domain documents.

## Hashes

| file | bytes | sha256 |
|---|---:|---|
| `shards/train-00000.bin` | 199,188,480 | `2648836bcfbf7a7978d4eac539d4a02c12b5c0cbdda345cdd9048aed4806335c` |
| `shards/val-00000.bin` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `shards/heldout-00000.bin` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `index.json` | 2,716 | `782b3e5cf8af58f2b7d60c6d7b9c2756de8c4696b8aabd1f426acfef2aa57c50` |
| `manifest.json` | 7,228 | `ec5d586c8a22ce38f2a78dd5ba59d2c7690a8eda1b6c3cca232561b60a82de7f` |

The 199,188,480-byte train shard is exactly 99,594,240 × 2 bytes: no padding.

## Exclusions and splits

- `plan.json` asks for `heldout: 0.01`, `val: 0.0`. The build produced **0**
  held-out documents and **0** val documents; both shards are empty.
- Accepted token 4,096-window count is 24,315 (99,594,240 ÷ 4,096). 14,391
  remainder tokens were dropped at document boundaries
  (`manifest.packing.remainder_tokens_dropped.train`).
- Four sampled subsets did not reach the shard (see above).

## Known defects

1. **Seven sources, not eleven.** The Kaggle description and
   `docs/45h-campaign-status.md` describe 11 subsets and "stackv2_edu code 31%".
   The packed shard has neither stackv2_edu nor peS2o, oercommons or pressbooks.
   There is **no code in this shard**.
2. **Empty val and held-out shards.** Both files are 0 bytes with the SHA-256 of
   the empty string. Any consumer that expects them to contain data must fail
   loudly, not train on an empty window.
3. **No clean held-out general split.** The 45-hour kernel carves 2,000,000
   general val tokens from the tail of its own stream, so the dataset's own
   held-out intent is not realised.
4. **Share-alike content is present.** `libretexts` contributes 7,172,096 tokens
   under CC-BY-SA. `docs/model-licensing.md` excludes CC-BY-SA by default unless
   a recorded decision is taken; no such decision is recorded in the files read
   here.
5. **`documents: 7` is a file count.** It must not be quoted as a document or
   article count.
6. **The secret scan is a filter, not a proof.** It found 467 candidate secrets
   and dropped 4 files, but that does not establish that no personal data
   remains. Re-scan before a release.

## Provenance

- `manifest.json` — builder 0.2.12, plan sha256
  `28e8d640d1fdd5bed67807ebed9d3b267b4e6ccd21352541505fc2dd750d3fa8`,
  source revisions and per-file hashes.
- `sample-report.json` — per-subset byte budgets, document counts, licence
  tallies and timings.
- `stats.json` — token, document, split, licence-mix and drop counts.
- Kaggle API `datasets view` and `datasets list` responses, read 2026-12-12.
