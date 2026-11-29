# Corpus build status

Status: **built once, measured, incomplete.** This records what exists in
`/home/shift/corpus/` on 2026-11-29, what failed, and the decisions taken. It is not an
estimate: every number below was produced by the build and is in `manifest.json`.

Rebuild: `cd /home/shift/corpus && bash build/run_all.sh` (seed 20261129, deterministic).

## Measured slices

| slice | rows | chars | ~tokens (chars/4) |
|---|---:|---:|---:|
| pile-filtered | 157,288 | 609,422,992 | 152,355,748 |
| rust-nix-docs | 1,624 | 8,560,481 | 2,140,120 |
| revision-pairs | 1,033 | 7,908,435 | 1,977,108 |
| harness-protocol | 3,004 | 21,075,488 | 5,268,872 |
| observation-parsing | 5,008 | 1,596,239 | 399,059 |
| arithmetic-calm | 26,000 | 7,911,993 | 1,977,998 |
| structured-formats | 7,913 | 6,717,584 | 1,679,396 |
| abstention | 8,500 | 4,284,958 | 1,071,239 |
| **total** | **210,370** | **667,478,170** | **166,869,540** |

Disk: 721 MB. Against the ~1.56 B token plan this is **≈11 %** — the corpus is real and the
gap is the finding.

## Security and provenance

- Secret scan over all 210 370 final records: **0 hits** (patterns for OpenAI/Anthropic
  keys, GitHub tokens, AWS keys, JWTs, private-key blocks, Slack/Google tokens, long bearer
  values).
- 52 records were **excluded pre-write** for credential-shaped strings (51 from the Pile,
  1 in a git revision). Excluded, not redacted, and never printed.
- Every record carries its `source` and `licence`; each slice has `slices/<name>.meta.json`
  with rows, chars, licences, source, build command, exclusions and seed.

## Decision: share-alike sources are stripped

`pile-filtered` retained StackExchange (CC-BY-SA-4.0) and Wikipedia (CC-BY-SA-3.0) on the
first build because the brief named them. That is inconsistent with rejecting CC-BY-SA
sources for weight release elsewhere, so **both sets are removed** and the slice is rebuilt
from the permissive remainder. The removal is recorded in the slice meta and is reversible
by config if a legal decision later permits them.

## What failed, and the mechanical fix

| gap | cause | fix |
|---|---|---|
| `review-to-edit` dropped | `gh` returned no review comment bodies for either repo | leave absent; do not pad with commit messages |
| Nix docs missing | Nixpkgs/nix.dev/NixOS manuals state no licence and are commonly CC-BY-SA | use **nixpkgs source text** (MIT) instead of manuals |
| `pile-filtered` short | local `training_data.jsonl.zst` is truncated: `zstd` stops at 2 101 346 304 bytes with `premature end` against 32 GiB advertised | re-download and **verify the uncompressed size** before rebuilding |
| `observation-parsing` 0.4 M tokens | capped at 1 000 rustc compilations | scale to ~10 000; linear, no duplication |
| `shards/` empty | no Python `tokenizers` runtime | use the Rust path with the existing 32k tokenizer |

## Next actions (acceptance)

1. Strip share-alike sets; rebuild `pile-filtered`; record the delta in the manifest.
2. Re-download the Pile, verify its uncompressed length, rebuild to the 600 M-char target.
3. Observation parsing to ≥4 M chars from 10 000 compilations; add nixpkgs source text.
4. Produce token shards with the Rust tokenizer; report tokens, not characters.
5. Re-run the secret scan and record the count.

Expected outcome: ~400–500 M tokens. The remaining distance to 1.56 B is a **sourcing
decision** — a larger permissive web corpus, or accepting share-alike text — and is not
resolved here.

## Correction: the nixpkgs pin (2026-11-29)

The first build pinned nixpkgs at `ac62194c…` and labelled it *"nixos-25.05 as of 2026-01-02"*.
That is a **May-2025 branch**, roughly eighteen months stale, and inconsistent with `flake.lock`,
which pins a 2026-04 nixpkgs. The label was wrong on its own terms.

Repinned to **`nixos-26.11`** (`113c61690ba6e41a3ad5d24e97c0e34f87667543`, the current stable
release) with the tarball's sha256 computed rather than copied, and the docs slice rebuilt
(19,919,877 chars used against a 20,000,000 cap). The reason for the old value is recorded in the
build script so it cannot be reverted silently.

Lesson for the build generally: a pin must name a revision *and* the branch it came from, and the
two must agree; a stale corpus source is invisible until someone checks the date.
