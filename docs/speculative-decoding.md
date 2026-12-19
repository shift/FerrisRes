# Speculative decoding (ngram-mod)

Status: **implemented behind a default-off flag, 2026-12-14.** Greedy-only on
the wired generation paths. **No tokens/sec speedup is claimed yet**: there is
no real-model evaluation harness run on this branch, and the verification loop
currently feeds draft tokens through the existing single-token decode APIs
rather than a batched incremental-attention kernel. Measure before claiming a
win.

## Design

The drafter is a constant-memory fixed hash-pool n-gram model, ported at the
design level from Betelgeuse's `ngram-mod` idea (Betelgeuse is MIT licensed;
no CUDA code was copied):

- **Pool**: `Vec<u32>` of `2^table_bits` entries. Default `table_bits = 22`
  gives 4,194,304 token-id slots = **16 MiB**, allocated once and never grown.
  `u32::MAX` is the empty sentinel.
- **Hash**: rolling LCG over the last `n_match` tokens (each token is mixed
  into the low bits, so small tables do not collide by construction). The
  pool stores the token that followed each hashed context.
- **Drafting**: look up the current context, then walk the chain, shifting the
  context window by each proposed token, until a miss or `n_max`. Chains
  shorter than `n_min` are discarded (variable draft length `n_min..=n_max`).
- **Updates**: prompt tokens and committed output tokens (including accepted
  draft tokens) are recorded into the pool. A pool-miss history shorter than
  `n_match` proposes nothing.
- **Scope**: `reset()` clears only the per-request rolling history. Pool
  entries can be shared across requests via `NgramModPool` +
  `NgramModDraftModel::with_pool` (and the CLI
  `--spec-ngram-mod-shared-pool` flag); per-request mode creates a fresh pool.
  `shared_pool: true` is metadata for callers; the actual sharing is the
  `Arc<Mutex<NgramModPool>>` passed to `SpeculativeDecoder`/`with_pool`.
- **Determinism**: hashing and chain walking are deterministic for a fixed
  config and token stream (no RNG).

The old growing-`HashMap` `NGramDraftModel` and `SpeculativeEngine` API remain
intact. The new code lives alongside them in `src/inference/speculative.rs`:
`NgramModConfig`, `NgramModPool`, `NgramModDraftModel`, `SpeculativeDecoder`,
`SpeculativeStats`, `verify_greedy_drafts`.

## Verification and rollback

Greedy target verification compares the target's argmax with each draft token
using the same first-maximum tie rule as the normal `LogitProcessor`. If the
longest accepted prefix has length `m < K`, the target's token at that position
is emitted as the correction and the remaining `K - m` draft tokens are
discarded. If all `K` match, one bonus token is emitted from the target's last
position.

KV rollback:

- **CPU (`CpuTokenGenerator`)**: `verify_draft_greedy` snapshots the small
  causal state (block prefix representations, partial count, shared-KV
  lengths) per draft token, feeds the draft block, restores the snapshot at
  `m`, and truncates every `CpuLayerKVCache` to `initial_len + m`
  (`CpuModelKVCache::truncate_all`). The rollback test compares KV keys/values,
  `block_reps`, and the next decode logits against a fresh decode of
  `prompt + accepted_prefix`.
- **GPU (`TokenGenerator` / `UnifiedTokenGenerator`)**: the KV cache length is
  an atomic counter; `LayerKVCache::truncate` / `ModelKVCache::truncate_all`
  reset it to `initial_len + m`, and later writes overwrite the slots. No GPU
  causal block-state snapshot is needed by these existing decode layers.
- **Full-forward teacher/student path in `main.rs`**: verification runs one
  full-sequence forward over `all_tokens + draft`; rejected drafts are simply
  never appended, so no rollback is needed (the whole prefix is recomputed per
  round).

### Performance honesty

The CPU and GPU generators use the existing single-token decode for each draft
token during verification (no incremental batched-attention API exists on those
paths yet). That is a **minimal correct loop**, not a measured speedup; on the
cached paths the target does the same number of token forwards as ordinary
decode. The `main.rs` teacher/student speculative path does verify a draft
block in one full-sequence pass, but recomputes the prefix each round and has
no KV cache. A real speedup requires a batched incremental verify kernel and a
real-model benchmark.

## Compatibility / refusals

Speculative decoding is **greedy-only** on all wired paths and refuses
incompatible options with named errors instead of silently changing the
distribution:

- `spec_sampling_unsupported`: `temperature != 0.0`.
- `spec_logit_processor_unsupported`: `top_k != 0`, `top_p < 1.0`,
  `repetition_penalty != 1.0`, `frequency_penalty != 0.0`, or
  `presence_penalty != 0.0`.
- `spec_context_extension_unsupported`: StreamingLLM/YaRN context extension on
  the GPU generator paths (KV compaction cannot be rolled back safely).
- `spec_invalid_params`: ngram-mod bounds (`table_bits` 1..=26, `n_match`
  1..=64, `n_min` 1..=128, `n_max` in `n_min..=128`) or a mismatched shared
  pool size.
- `spec_streaming_unsupported`: `generate_stream` in the GPU generators logs
  an error and returns no tokens; use `generate`.

There is no grammar-constrained decoding in these generators yet; if one is
added it must either be applied safely during verification or refused by name.

## Configuration and CLI

Library configs (`CpuGenerateConfig`, `GenerateConfig`,
`UnifiedGenerateConfig`) gained `speculative: Option<SpeculativeConfig>`,
default `None`. With `None` the existing generation paths run unchanged.

`ferrisres infer` and `ferrisres serve` expose:

- `--spec-type ngram-mod` (default off; omit to disable)
- `--spec-ngram-mod-n-match N` (default 4)
- `--spec-ngram-mod-n-min N` (default 1)
- `--spec-ngram-mod-n-max N` (default 8)
- `--spec-ngram-mod-table-bits B` (default 22 = 16 MiB)
- `--spec-ngram-mod-shared-pool` (reuse one pool across requests)

`infer` refuses `--spec-type` with a non-zero `--temperature` by name. `serve`
runs greedy (temperature 0) when speculative is enabled; its existing default
sampling path is untouched when the flag is off.

Wired paths: `CpuTokenGenerator` (native checkpoints and looped/tied student
models), `TokenGenerator` (BlockAttnRes GPU skeleton), `UnifiedTokenGenerator`
(GPU any-architecture), and the `main.rs` full-forward teacher/student paths.
The GPU generators' `generate_stream` refuses by log/empty stream as noted
above.

## Stats and observability

`SpeculativeStats` tracks:

- `calls`: draft proposal calls
- `drafts_generated`: proposals returning at least one token
- `drafts_accepted`: proposals whose whole block was accepted
- `draft_tokens_proposed` / `draft_tokens_accepted`
- `bonus_tokens`
- `acceptance_rate()` = accepted draft tokens / proposed draft tokens
- `draft_acceptance_rate()` = fully accepted blocks / generated drafts

Stats are logged with `tracing` event `speculative_stats`, returned through
`last_speculative_stats()` on the generators, and can be published to an
optional `Arc<Mutex<SpeculativeStats>>` sink in `SpeculativeConfig::stats`.
The synthetic benchmark test also prints tokens/sec and acceptance for a tiny
model, explicitly labelled synthetic/unmeasured for real models.

## Tests

- `src/inference/speculative.rs` (21 tests including the preserved legacy
  `NGramDraftModel`/`SpeculativeEngine` tests): determinism, fixed memory bound
  (pool size never grows), prompt/committed-token updates, variable
  `n_min..n_max` and chain-miss truncation, start-of-history truncation,
  shared-pool cross-request hit, invalid-param named errors, sampling/penalty
  refusals, forced hit/miss/partial verification, stats + sink.
- `src/inference/cpu_generator.rs` (8 new speculative tests): default-off,
  output equality vs non-speculative greedy on a tiny looped MoE model for
  `n_max` = 1, 2, 3, 5, forced all-hit/all-miss/partial-accept on a
  copy-last-token synthetic model, KV/block-state rollback equals a fresh
  decode of the accepted prefix, sampling/logit-processor refusal, and a
  synthetic tokens/sec + acceptance measurement report.
- `tests/speculative_gpu.rs`: GPU parity smoke test on a tiny zero model
  (skips with `skipped: no adapter` when no wgpu adapter is present); checks
  greedy output equality, stats, and sampling refusal.
- Existing speculative/generator/kv tests are preserved and pass.

## Remaining gaps

- **No real-model speedup measurement.** Need the eval harness + a real model
  checkpoint and an incremental batched verification kernel (CPU and GPU)
  before quoting throughput gains.
- **No neural draft model.** Only the ngram-mod drafter; the
  `DraftModel` trait can host one later.
- **Greedy-only.** Correct speculative rejection sampling for temperature/top-k/
  top-p and safe verification with penalties/grammar are not implemented and
  are refused by name.
- **Streaming GPU generators** do not support speculative decoding yet.
- **Shared pool in `serve`** shares table entries via the `SpeculativeConfig`
  pool when the CLI flag is used; per-request history reset semantics are
  covered by tests, but concurrent-request contention on the single mutex pool
  is not benchmarked.
