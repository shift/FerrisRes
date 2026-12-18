# Diffset / sparse-delta overlay — P1 results record

**Phase:** P1 (sparse-delta substrate + identity gates on `gw`).
**Acceptance criteria:** frozen in `docs/research/diffset-acceptance.md`
(never edited after results; this file records outcomes).
**Host:** `gw` (`shift@192.168.1.148`), Intel i5-8400T, CPU path, no GPU.
All runs under `systemd-run --scope -p MemoryMax=6G`, `nice -n 19`,
`ionice -c3`, `--threads 3`. Gateway showed no latency/packet-loss
degradation during any run.

## Model and artefacts

- Base: `~/models/MiniCPM5-1B-Q4_K_M.gguf`, 688,065,920 bytes.
- Tokenizer: GGUF-embedded (`llama-bpe` pre-tokenizer), verified identical
  to `llama-tokenize` on `gw` (P0 baseline).
- Prompt corpus: `docs/research/diffset-prompt-corpus.txt` — 20 fixed
  prompts, defined at P1 time and frozen from here on (the frozen
  acceptance doc references "the fixed 20-prompt corpus"; this file is
  that corpus). Tokenized with the GGUF's own tokenizer, BOS stripped
  (metadata `add_bos_token=false`).

## Identity gates (P1, criterion #1–#4) — ALL PASS [M]

Run: `FERRISRES_MINICPM_GGUF=~/models/MiniCPM5-1B-Q4_K_M.gguf
FERRISRES_PROMPT_CORPUS=docs/research/diffset-prompt-corpus.txt
cargo test --release --lib sparse_overlay_gw_identity_gates -- --ignored`
on `gw` (commit `e88ee71`).

| Gate | Criterion | Result |
|------|-----------|--------|
| (a) | Empty overlay → logits bit-identical to base | **PASS** on 20/20 prompts |
| (b) | apply → remove → logits bit-identical to base | **PASS** on 20/20 prompts |
| (c) | A → B → A → logits bit-identical to A | **PASS** on 20/20 prompts |
| (d) | Parity vs patched-F32 reference, `max|Δlogit| ≤ 1e-3` | **PASS**, worst `max|Δlogit| = 1.46e-4` over the corpus |

Overlay A = `blk.0.q_proj[0,0] += 0.25`; overlay B = `blk.1.k_proj[0,0]
-= 0.25`. The patched-F32 reference carries the same tensor as F32 with
`(dequant(base) + delta)` at (0,0); the test model carries the base plus
the output-space correction `y[row] += delta * x[col]`.

One test bug was found and fixed en route (recorded, not hidden): the
first corpus run failed gate (a) on prompt 1 because the previous
iteration's gate (d) left overlay A attached, so prompt 1's `base` was
computed *with* the correction. Fixed by detaching at the top of each
iteration (`model.sparse_overlay = None`). The fix is in `e88ee71`.

## End-to-end CLI behaviour on `gw` [M]

- `infer --sparse-overlay` with an empty overlay: greedy output
  identical to base (` Paris, la capitale de la France, Paris, est`).
- With overlay A (delta 0.25): greedy output identical to base —
  consistent with the measured parity of 4.1e-5 on logits, below the
  argmax-flip threshold.
- With delta 100.0 at `blk.0.q_proj[0,0]`: greedy output visibly changes
  to ` a city with a rich history and cultural heritage. It is`, proving
  the output-space correction takes effect at runtime.
- Precondition refusal: an overlay pinning `expected_old: 999.0` at
  `blk.0.q_proj[0,0]` is refused by name:
  `precondition mismatch: expected OLD 999, base dequantizes to 0.06485009`.
- `edit apply` without `--model-path` refuses by name:
  `edit apply requires --model-path: preconditions are validated against
  the base, and an unchecked overlay is refused`.
- `edit record --delta` with a payload whose SHA-256 differs from the
  episode's `delta_sha` refuses by name (hashes printed).
- `edit remove` prints the runtime-only rollback receipt (base immutable,
  quant GEMV untouched, removal bit-identical to base).

## Prefill / decode delta (criterion #8) — recorded [M]

Single-run wall-clock on `gw` (production gateway; run-to-run noise ±2%):

| Run | prefill_ms | decode_ms | decode tok/s |
|-----|-----------|-----------|--------------|
| base (no overlay) | 412 | 1196 | 10.03 |
| empty overlay | 392 | 1217 | 9.85 |
| overlay A (1 entry) | 395 | 1183 | 10.14 |

The per-entry correction cost (`delta * x[col]` after the fused quant
GEMV) is within run-to-run noise at nnz=1. A dedicated multi-entry
timing sweep is deferred to P4.

## Test suite

- Dev box: `cargo test --release --lib` → **2197 passed, 0 failed,
  14 ignored** (commit `cda8ff6`/`e88ee71` tree).
- New/updated tests: `edit::sparse_delta` (10), `edit::overlay_sidecar`
  (4), `edit::ledger`/`episode`/`cli` (14), `model_mapper` wiring test
  (1), gw identity-gate test (1, `#[ignore]`, env-gated).

## Commits

- `cda8ff6` feat(edit): wire sparse-delta overlay into the quant forward
  path (P1)
- `e88ee71` test(edit): run gw identity gates over the frozen 20-prompt
  corpus

## Not yet done (next phases)

- P2: oracle harness + apparatus refusal checks (criterion #6:
  `apparatus_diff_refusals > 0`, #7: `guard_integrity_violations = 0`).
- P3: case-based retrieval baseline (time-split, random-coordinate
  control); Row B only if a real held-out failure cluster with a
  deterministic repro exists, else BLOCKED.
- P4: rows + metrics + negatives; multi-entry timing sweep.