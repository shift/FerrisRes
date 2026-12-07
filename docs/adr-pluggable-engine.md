# ADR: pluggable inference backends

Status: accepted, phase 1 in progress (`feat/engine-backends`).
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
    /// Zero-copy slice when the backend stores f32 contiguously.
    fn keys(&self, layer: usize) -> Option<&[f32]>;
    fn values(&self, layer: usize) -> Option<&[f32]>;
    /// Dequantising fallback: [start, end) x kv_dim.
    fn get_range(&self, layer: usize, start: usize, end: usize) -> (Vec<f32>, Vec<f32>);
    fn len(&self) -> usize;
    fn capacity(&self) -> usize;
    fn kv_dim(&self, layer: usize) -> usize;
    fn reset(&mut self);
    fn memory_bytes(&self) -> usize;
}
```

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

| metric | 128 | 512 | 2k | 8k |
|---|---|---|---|---|
| TTFT / prefill ms | | | | |
| prefill tok/s | | | | |
| decode tok/s | | | | |
| peak RSS | | | | |
| KV bytes/token | | | | |

Plus, per lossy backend: max-abs logit divergence vs dense at the same prompt.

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

## Phases

1. `CachedKv` trait + adapters for **every** KV candidate above, runtime
   `--kv-cache`, `--engine` parsing, dense bit-identical, and a benchmark
   harness that emits one scorecard row per candidate.
2. `LinearBackend` fused vs dequant for every quant tensor type actually
   present, plus `--attention` and `--prefill` candidates.
3. `DecodeStrategy` standard/speculative/mtp/block with acceptance telemetry.
4. Derive `auto`/preset defaults from the measured matrix; publish it and
   delete or mark experimental anything that loses or changes semantics.

## Non-goals

- A dynamic plugin ABI. Backends are compiled in and selected by enum.
- Swapping tokenizer or model architecture at runtime.
- Claiming a win without a scorecard row.
