# Diffset / sparse-delta overlay — pre-registered acceptance (FROZEN)

**Status: FROZEN before any P1 result was produced.** Per the task's honesty
rule this file is never edited after results exist. Any change would be a
new, separately-versioned pre-registration, not an edit of this one.

This document freezes the acceptance criteria for the sparse-delta overlay
substrate (Row A) and the case-based repair-reuse baseline (Row B) before any
measurement is taken on `gw`.

## Host and method

- **Row A numerics may only be measured on `gw` (`shift@192.168.1.148`).**
  Dev-box or CI numbers are never substituted. If `gw` is unreachable, Row A is
  reported **BLOCKED**, not approximated.
- `gw` is a production multi-WAN gateway (Suricata). Every run uses
  `--threads <= 3`, `nice -n 19`, `ionice -c3`, and
  `systemd-run --scope -p MemoryMax=<cap>`. Loopback binds only. Any observed
  latency/packet-loss degradation aborts the run and is recorded.
- Model under test: **MiniCPM5-1B Q4_K_M** (`~/models/MiniCPM5-1B-Q4_K_M.gguf`).
- Every number is tagged `[M]` (measured) or `[E]` (estimated). Base GGUF,
  adapter, dataset, tokenizer and checkpoint are SHA-256 pinned; a mismatch is
  refused by name.

## Frozen thresholds

| # | Criterion | Frozen bound | Notes |
|---|-----------|--------------|-------|
| 1 | Correction parity: `max|Δlogit|` between the output-space correction and a patched-F32-weight reference forward | **≤ 1e-3** | Over the fixed 20-prompt corpus, greedy decode. |
| 2 | Empty overlay → greedy output | **bit-identical to base** | Identity gate (a). |
| 3 | apply → remove → greedy output | **bit-identical to base** | Identity gate (b). |
| 4 | A → B → A → greedy output | **bit-identical to A** | Identity gate (c). |
| 5 | Control-suite regression (held-out structural validity / NLL) | **≤ 2%** relative | Anchored to **BASE**, not to the parent overlay. |
| 6 | `apparatus_diff_refusals` on deliberately bad fixtures | **> 0** | The apparatus must refuse bad fixtures by name. |
| 7 | `guard_integrity_violations` | **= 0** | No semantic-key/offset or precondition guard may be bypassed. |
| 8 | Pre-fill / decode tok/s delta vs base | **recorded** `[M]` | Reported, not gated; also re-prefill cost after swap. |
| 9 | Row B: real held-out failure cluster | **≥ 1 red→green** | Only with a deterministic repro; otherwise Row B is BLOCKED. |

## Identity gates (P1, on `gw`)

The overlay must pass all four identity gates on the fixed 20-prompt corpus
before any training or capability claim:

- **(a)** empty overlay is bit-identical to the base;
- **(b)** apply → remove is bit-identical to the base;
- **(c)** A → B → A returns to A bit-identically;
- **(d)** correction parity vs the patched-F32 reference within bound #1.

**Any identity failure → STOP and report.** No training, no capability row.

## Scope constraints (frozen)

- Semantic keys only: `(tensor_name, row, col)` + base SHA + shape + dtype.
  Never a memory, file or GPU-buffer offset.
- Per-entry precondition = expected OLD dequantized value (or its hash); load
  refuses on mismatch.
- Apply as an **output-space correction** `y[row] += delta * x[col]` after the
  unchanged fused quant GEMV. No materialized F32 weights, no quant-block
  rewriting, no per-element kernel branches.
- Base immutable. **No on-disk merge into a K-quant base, ever.** Rollback =
  drop the correction.
- No NF4/QLoRA fallback. If memory forces it, STOP and report.

## Negative-result policy

Negative results are recorded, not hidden. The apparatus must demonstrably
refuse bad fixtures (criterion #6); a harness that cannot fail is not accepted.