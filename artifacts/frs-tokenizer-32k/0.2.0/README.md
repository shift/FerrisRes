# frs-tokenizer-32k / 0.2.0

BPE with byte-level fallback, no normalisation, 32,768 tokens, and the full
**33-token frozen special block** from `docs/tokenizer.md`. This supersedes
0.1.0, which carried only 18 specials and therefore could not represent the
agentic loop.

| file | purpose |
|---|---|
| `tokenizer.json` | the `tokenizers` artefact |
| `special_tokens.json` | the 33 frozen specials and their ids |
| `sample-manifest.jsonl` | path, SHA-256, size and licence of every training file |
| `SHA256SUMS` | hashes of the three files above |

`tokenizer.json` SHA-256:
`1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424`

Vocabulary: **32,768**. `special_tokens.json` contains **33** entries. Every
special encodes to exactly one token and decodes back to the same string.

## Sample

The training sample is the deterministic agentic corpus
`runs/frs-s-agentic-32k/` (gitignored), produced by
`scripts/agentic_corpus/generate.py`:

| part | records | bytes |
|---|---:|---:|
| templates (agentic loop, tools, vision, quarantine, prose) | 83 | ~203 KB |
| this repository (Rust, Nix, Markdown, JSON/TOML, shell, Python) | 459 | ~6.44 MB |
| **total** | **542** | **6,746,490** |

The corpus is: 6,292,042 bytes of train (`train.jsonl`, 514 records) and
454,448 bytes of val (`val.jsonl`, 28 records). Everything is
**AGPL-3.0-or-later**: repository text under the repository licence, templates
authored here under the same licence. No external corpus is used.

Corpus identity (hash over the train/val SHA-256 values):

`d811f9954c1d745fa58eb08d13c45280bc5f1bff4cc8fb3004521a85631dbacd`

## Reproduce

```bash
# 1. corpus (deterministic; fixed seed 20261207, sorted inputs)
python3 scripts/agentic_corpus/generate.py --out runs/frs-s-agentic-32k

# 2. tokenizer
nix develop -c bash -c 'cd /path/to/FerrisRes && cargo build --release --bin ferrisres'
scripts/tokenizer/rebuild_agentic_32k.sh \
  --corpus runs/frs-s-agentic-32k \
  --out artifacts/frs-tokenizer-32k/0.2.0 \
  --bin target/release/ferrisres \
  --licence AGPL-3.0-or-later \
  --force
```

Two generator runs produced the same `train.jsonl`
(`8dab6c62…c3d3e9`) and `val.jsonl` (`80656634…9047f3`). Re-training on the
same corpus produced the same `tokenizer.json` hash above.

`sample-manifest.jsonl` lists `corpus.json`, the generator manifest and the
two JSONL files with their SHA-256 values. The generator manifest records the
459 repository paths and their full-file hashes, so a reviewer can rebuild the
exact sample from the pinned git commit.

## Verification

* specials: 33/33 encode as a single token with the id in
  `special_tokens.json`, and decode back exactly;
* round trip: 2,000 deterministic cases (random UTF-8, lossy random bytes,
  whitespace-heavy ASCII) had 0 failures; tabs, trailing spaces and `\n`
  survive exactly;
* fertility (tokens per byte, this tokenizer): English 0.2360, Rust 0.2852,
  JSON 0.2964, German 0.1812. See `docs/tokenizer-0.2.0.md` for the table.
