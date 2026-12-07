# ADR: pluggable inference backends

Status: accepted; phase 1 implemented on `feat/engine-backends`. Measured rows
live in [`engine-scorecard.md`](engine-scorecard.md). No lossy backend is
promoted to a default; `auto` stays dense.
Context: FerrisRes should be able to outperform other inference engines on the
workloads it targets (agentic loops, tool-heavy prompts, long context) without
forking the decode path per idea.

## Decision

Expose a **small number of orthogonal runtime axes**, resolved into one
`EngineConfig`, instead of a generic "swap anything" plugin system. Each axis
has a trait, a strict correctness contract, and a benchmark gate. A backend
becomes a default only when it wins the scorecard.

```
--engine auto|agentic|speed|memory
--kv-cache dense|turboquant|recurrent
--attention dense|paged|sparse
--gemv dequant|fused
--decode standard|speculative|mtp
--prefill full|chunked
```

Presets are sugar over the axes; explicit flags always win.

## Traits

### `CachedKv` (phase 1)

The in-generation KV store. Must support both zero-copy access (dense) and
dequantising range access (compressed), so the attention loop can stay fast on
the dense path and correct on the compressed path.

```rust
trait CachedKv {
    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]);
    /// Zero-copy slice only when the backend stores f32 contiguously.
    /// `None` means the caller must use the copying path.
    fn keys(&self, layer: usize) -> Option<&[f32]>;
    fn values(&self, layer: usize) -> Option<&[f32]>;
    /// Allocating fallback: [start, end) x kv_dim. Prefer `copy_range_into`
    /// in the hot loop.
    fn get_range(&self, layer: usize, start: usize, end: usize) -> (Vec<f32>, Vec<f32>);
    /// Allocation-free fallback. Default impl writes through `get_range`;
    /// compressed backends override to dequantise directly into the buffers.
    fn copy_range_into(&self, layer: usize, start: usize, end: usize, k: &mut [f32], v: &mut [f32]) {
        let (kk, vv) = self.get_range(layer, start, end);
        k.copy_from_slice(&kk);
        v.copy_from_slice(&vv);
    }
    fn len(&self) -> usize;
    fn capacity(&self) -> usize;
    fn kv_dim(&self, layer: usize) -> usize;
    fn reset(&mut self);
    fn memory_bytes(&self) -> usize;
}
```

Trait-boundary rule: `keys`/`values` are the **only** zero-copy fast path and
are valid solely for contiguous per-layer f32 layouts. A paged or per-head
strided backend returns `None`; the attention loop then uses
`copy_range_into`, which the attention axis may specialise later. Phase 1 must
not add paged block-addressing glue to `CachedKv`; block addressing belongs to
`AttentionBackend` in phase 2, and `paged` stays classified (with a reason) in
the matrix until then.

## Numerical contract

Every backend declares one of three classes, and tests enforce it:

| class | meaning | test |
|---|---|---|
| **exact / bit-identical** | same f32 operations, same order | logits and sampled tokens equal bit-for-bit to `dense` |
| **near-exact (reordered)** | different reduction order or layout, same mathematics | max-abs logit diff <= epsilon (start `1e-4` relative) and identical greedy tokens on the test prompts |
| **lossy / semantic** | quantised KV, summaries, sparse/hull attention | report max-abs logit diff and token-match rate; never a silent default |

`basic` must prove bit-identical (it is plain per-layer `Vec<f32>`); `fused`
GEMV may be near-exact where reduction order changes and must state which
tensor types fall in which class.

## Compatibility matrix

Invalid or gated combinations are rejected at startup with a named reason:

| axis pair | rule |
|---|---|
| `recurrent`/`hull`/`two_phase` + `--prefix-cache` | refuse: no position semantics to restore |
| `paged` KV + `--attention dense` | refuse until the attention axis lands |
| `speculative`/`mtp` + lossy KV | allow but not under `--engine auto`; draft acceptance is measured |
| `chunked` prefill + `recurrent` | refuse until recurrent state updates are defined at chunk boundaries |
| any lossy backend under `--engine auto` | never selected; `auto` resolves to exact defaults only |

Rules:
- `dense` and `basic` are exact and must keep the current logits bit-identical.
- `turboquant` (3-bit) is lossy; it must pass a logit-divergence and
  token-match gate before being selectable outside `--engine memory`.
- Prefix snapshots are stored as f32 and re-inserted through the selected
  backend. Backends with no position semantics (`recurrent`) refuse
  `--prefix-cache` explicitly.

### `AttentionBackend` (phase 2)

Consumes a `CachedKv` and produces the context vector. `dense` is the current
loop; `paged` adds block allocation for long/multi-session contexts; `sparse`
is experimental and must be labelled as changing semantics.

### `LinearBackend` (phase 2)

`dequant` (dequantise then dot) vs `fused` (GEMV directly on quant blocks). The
fused path already exists for Q4_K/Q6_K/Q8_0/F16; phase 2 makes it the default
where the tensor type supports it and measures the gain.

### `DecodeStrategy` (phase 3)

`standard`, `speculative` (n-gram/`DraftModel` verify loop), `mtp` (native
multi-token prediction). Reports acceptance rate and tokens/verify.

## Guardrails

1. Exact backends stay bit-identical; a regression test compares logits and
   sampled tokens against `dense`.
2. Lossy backends report max-abs logit divergence and token-match rate, and are
   never silently selected by `auto`.
3. Unsupported combinations fail loudly at startup.
4. Every profile is measured by the scorecard below before it can be a default.

## Scorecard

Run on an idle host, same model and prompt lengths, against the reference
engine (llama.cpp) where applicable.

### Controls (fixed so rows stay comparable across phases)

- **Threads pinned** to a fixed count (record it; do not let the scheduler
  choose). Record the CPU governor/load if available.
- **Warmup**: one discarded run per backend, then the measured run; model load
  excluded from prefill/decode timing.
- **Sampling**: `temperature=0` greedy for all correctness rows; a separate
  sampled row only where throughput depends on sampling.
- **Workload shapes**: measure two prompt families, not one — (a) repeated
  neutral text for the raw context curve and (b) a tool-heavy agentic prompt
  (system + canonical tool block + history) so the result matches the target
  workload. Report both.
- **Concurrency**: single-stream primary; a multi-session row only once
  `paged` lands.
- **Repeat** each timed row 3x and report median + min/max.

| metric | 128 | 512 | 2k | 8k |
|---|---|---|---|---|
| TTFT / prefill ms | | | | |
| prefill tok/s | | | | |
| decode tok/s | | | | |
| peak RSS | | | | |
| KV bytes/token | | | | |

Plus, per lossy backend: max-abs logit divergence vs dense at the same prompt
and the token-match rate.

## Evaluation matrix (evaluate every candidate, do not pre-pick a winner)

Every existing implementation must be assessed, even if the conclusion is
"not drop-in". The deliverable is a measured matrix, not a shortlist.

### KV storage (`--kv-cache`)

| candidate | module | drop-in? | what to measure |
|---|---|---|---|
| `dense` | `model_mapper::DenseKvCache` | yes (baseline) | prefill/decode tok/s, RSS |
| `basic` | `compressed_kv::BasicKVCache` | yes | must be bit-identical to dense |
| `turboquant` | `turboquant_kv::TurboQuantKVCache` | yes (lossy) | tok/s, RSS, max logit diff, token match |
| `recurrent` | `recurrent_kv::RecurrentKVCache` | no (block summaries) | semantics, tok/s, divergence |
| `hull` | `hull_kv_cache::HullKVCache` | unknown | semantics, tok/s, divergence |
| `paged` | `paged_attention::BlockAllocator` | unknown | allocation overhead, long-context RSS |
| `two_phase` | `two_phase::KVCache` | unknown | semantics, tok/s |
| `student` | `student_kv_cache::ModelKVCache` | no (student path) | scope only |

### Attention (`--attention`)

`dense` (current), `paged`, `sparse`/hull. Record which are semantically exact
and which change attention.

### Weight matmul (`--gemv`)

`dequant` (dequantise then dot) vs `fused` per GGUF tensor type (Q4_K, Q6_K,
Q8_0, F16, IQ2/IQ3). Measure tok/s per type; require logit equality.

### Decode (`--decode`)

`standard`, `speculative` (`DraftModel`/`SpeculativeEngine`), `mtp` (native),
`block` (`BlockDraftModel`). Measure acceptance rate, tokens/verify, decode
tok/s, and output match vs standard greedy where the draft is exact.

### Prefill (`--prefill`)

`full` vs `chunked`; measure TTFT and peak RSS at 2k/8k.

## Phase 1 result (measured)

`docs/engine-scorecard.md` is the row-per-candidate output of
`examples/kv_cache_scorecard.rs` on MiniCPM5-1B (greedy, 8 decode tokens).
Phase 1 conclusions:

| candidate | classification | why |
|---|---|---|
| `dense` | exact drop-in, default | reference f32 layout; zero-copy `keys`/`values` |
| `basic` | exact drop-in | separate f32 layout; logit diff vs dense is exactly `0.0` |
| `turboquant` | approximate, selectable | 3-bit per-group; 8/8 greedy token match at 128/512 but max-abs logit divergence up to ~8.5, so it is not promoted and `auto` never picks it |
| `recurrent` | approximate, selectable for generation | reuses the TurboQuant recent window; block summaries are not consumed by standard causal attention, so it is semantically different once eviction runs. Refuses `--prefix-cache` |
| `hull` | not usable | `HullKVCache` stores projected 2-D hull points, not per-position K/V |
| `two_phase` | not usable | `two_phase::KVCache` owns wgpu GPU buffers; no CPU K/V view |
| `paged` | attention-layer building block | `BlockAllocator` stores block metadata, not K/V values |
| `student` | student-path only | `student_kv_cache::ModelKVCache` carries block/visit state for the student model, not a teacher position-indexed KV store |

Prefix cache: `dense`, `basic` and `turboquant` persist f32 snapshots and
re-insert them through the selected backend. `recurrent`, `hull`, `two_phase`
and `paged` refuse `--prefix-cache` at startup.

Gaps recorded honestly: 2k/8k rows are **not** measured. A 2k dense prefill
exceeded the 40-minute wall budget while another release build saturated the
host, so only 128/512 rows exist. The harness also does not yet pin threads,
run a discarded warmup, take a median of 3, or measure the tool-heavy prompt
family required by the controls above. The scorecard must be rerun on an idle
host with those controls before phase 4 derives any default.

## Phases

1. `CachedKv` trait + adapters for every candidate that is genuinely a
   position-indexed KV store (`dense`, `basic`, `turboquant`, `recurrent`,
   `two_phase`); `hull`/`paged`/`student` are classified in the matrix with a
   reason and get no transitional glue until the attention axis defines block
   addressing. Runtime `--kv-cache`, `--engine` parsing, dense bit-identical,
   and a benchmark harness that emits one scorecard row per candidate.
2. `LinearBackend` fused vs dequant for every quant tensor type actually
   present, plus `--attention` and `--prefill` candidates.
3. `DecodeStrategy` standard/speculative/mtp/block with acceptance telemetry.
4. Derive `auto`/preset defaults from the measured matrix; publish it and
   delete or mark experimental anything that loses or changes semantics.

## Non-goals

- A dynamic plugin ABI. Backends are compiled in and selected by enum.
- Swapping tokenizer or model architecture at runtime.
- Claiming a win without a scorecard row.
