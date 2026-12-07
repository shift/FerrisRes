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

## Phases

1. `CachedKv` trait + `--kv-cache dense|turboquant`, dense bit-identical,
   `--engine` parsing, tests and a first scorecard column.
2. `LinearBackend` fused default + `--attention paged`/`--prefill chunked`.
3. `DecodeStrategy` speculative/MTP with acceptance telemetry.
4. Choose `auto`/preset defaults from measured scorecards; document the matrix.

## Non-goals

- A dynamic plugin ABI. Backends are compiled in and selected by enum.
- Swapping tokenizer or model architecture at runtime.
- Claiming a win without a scorecard row.
