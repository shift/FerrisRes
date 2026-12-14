# Wire the prefix KV cache into the request path

Status: **implemented (verified)** on `feat/prefix-cache-wiring`, based on
`integrate/kernels` @ `81e4e70`.

## Behaviour (one)

`ferrisres infer` uses `PrefixKvCache` with the model-artefact fingerprint,
runtime config identity, tokenizer hash/version and principal scope. A second
call with a shared token prefix prefills **only the suffix** and produces the
same next-token logits as a cold call within 1e-5.

## Flags and defaults

- `--prefix-cache <dir>` — **opt-in, off by default**. Without the flag the
  infer path is the original full prefill (no cache opened, no directory
  created).
- `--cache-budget-bytes <n>` — in-memory LRU byte budget; default **64 MiB**
  (`64 * 1024 * 1024`). Evictions are counted; the disk tier is separate and
  checksummed.
- Principal scope: `FERRISRES_PRINCIPAL` when set, else `USER`, else `LOGNAME`,
  else an explicit unscoped entry. A different scope never reads or reuses
  another scope's entry.
- The disk directory is created when the flag is used. Entries are keyed by
  SHA-256 over model fingerprint + tokenizer version + scope + exact token ids;
  longest-prefix lookup is used and a miss is always a full prefill.

## What is real

- `src/inference/prefix_kv_cache.rs` — public prefix KV store (SHA-256 exact
  token-prefix key, longest prefix, LRU byte budget, atomic checksummed disk
  tier, corruption/truncation as miss, scope isolation, named
  `PrefixKvError::PrefixMismatch`). The snapshot format was updated for the
  current `ModelKVCache`: per-layer `len` (ring/shared-KV slots), per-visit
  `block_reps` (`Vec<Vec<Vec<f32>>>`), PLE prefix, token ids, and shape
  validation before a restored snapshot is used. A shape or token mismatch is a
  miss, never a wrong answer.
- `src/inference/prefix_cache_wiring.rs` — `PrefixSession` (model/tokenizer/
  principal scope), `prefill`, lookup/insert helpers, `artifact_fingerprint`
  (path/name/length/mtime plus content SHA-256 for small artefacts ≤1 MiB),
  `fingerprint_with_config` (mixes the runtime configuration identity), and
  `principal_from_env`.
- `src/main.rs` — only the infer path changed:
  - native checkpoint path: `CpuTokenGenerator::generate_with_prefix_session`
    (miss = batch prefill, hit = restore snapshot and decode only the suffix,
    then insert the full prompt) and the shared-KV `generate_student` path;
  - `--student` path: both `generate_cpu_generator` and `generate_student`;
  - teacher and skeleton paths log a named `prefix_cache_unsupported` warning
    and run the full forward (no wrong answer);
  - `--visits` override on the CPU generator skips the cache with a named
    warning because the snapshot covers the checkpoint's trained visits.
- `src/inference/cpu_generator.rs` — snapshot restore/export for the
  `CpuModelKVCache` generator (including shared-KV source slots and PLE prefix),
  used only when a prefix session is passed.
- Suffix prefill uses the existing `forward_decode` path one token at a time:
  current `CpuBlockAttnResModel` has no batched `start_pos` API. This is correct
  (`max |Δlogit|` below 1e-5) and counts only the suffix as prefilled, but the
  wall-clock win is smaller than the token-count win. Batched suffix prefill
  remains an explicit gap.

## Tests

- `tests/prefix_cache_wiring.rs` — 7 tests:
  - `warm_prefix_prefills_only_the_suffix` (plus a `prefix_cache_wiring_`-named
    equivalent for the verify filter): 300-token prompt / 200-token shared
    prefix, asserts `covered_len == 200`, `prefilled_tokens == 100`, disk-tier
    hit on a fresh session, and logits equal to cold prefill within 1e-5;
  - `different_principal_is_a_miss` (plus named equivalent): different
    principal/model fingerprint/tokenizer version miss, and the original
    principal still hits;
  - `prefix_cache_wiring_invalidation_scope_budget_and_corruption`: same-length
    config content change changes the fingerprint; runtime-config change
    changes `fingerprint_with_config`; zero budget evicts and still matches
    cold logits; LRU stays within budget with evictions; corrupt disk entry is
    a miss with `disk_corrupt == 1` and cold-equal logits;
  - `prefix_cache_wiring_prefix_mismatch_is_a_miss_not_a_wrong_answer`: changing
    one token inside the shared prefix misses and matches cold logits;
  - `prefix_cache_wiring_tiny_end_to_end_infer_with_warmed_prefix`: runs the
    real `ferrisres infer` binary on a synthetic native checkpoint with
    `--prefix-cache`; asserts warm-up logs `prefilled_tokens=200`, second call
    logs `covered_tokens=200` / `prefilled_tokens=100` and stdout equals a cold
    infer, a different `FERRISRES_PRINCIPAL` misses (`prefilled_tokens=300`),
    and a same-length config edit invalidates (`prefilled_tokens=300`).
- Library tests in `src/inference/prefix_kv_cache.rs`: 12 tests (11 active + 1
  ignored timing benchmark), covering miss→hit suffix-only, longest prefix,
  model/tokenizer/scope isolation, insert mismatch refusal, byte-budget
  eviction, disk checksum/truncation corruption, exact disk round trip,
  equality with dense, PLE, and long prompts.

Verification run:

```
CARGO_TARGET_DIR=/home/shift/code/ferris-target-prefix-cache nix develop --command cargo check --all-targets
CARGO_TARGET_DIR=/home/shift/code/ferris-target-prefix-cache nix develop --command cargo test -p ferrisres --test prefix_cache_wiring
CARGO_TARGET_DIR=/home/shift/code/ferris-target-prefix-cache nix develop --command cargo test -p ferrisres --lib prefix_kv_cache
```

`cargo test -p ferrisres prefix_cache_wiring` also selects the named
`prefix_cache_wiring_*` tests and the wiring module; the explicit test target
above runs all 7 integration tests including the task-named
`warm_prefix_prefills_only_the_suffix`.

Result: `cargo check --all-targets` green; 7/7 integration tests pass
(`finished in 21.91s`); library prefix-cache tests: 11/11 active pass, 1
ignored timing benchmark. Measured warm vs cold max logit difference on the
300-token / 200-shared-prefix synthetic model: **1.7881393e-7** (threshold
1e-5); empty-cache path also 1.7881393e-7. CLI e2e run on the synthetic native
checkpoint: warm-up `prefilled_tokens=200`, second call `covered_tokens=200` /
`prefilled_tokens=100`, stdout byte-identical to cold infer; different principal
and changed config both `prefilled_tokens=300`; disk tier hit on a fresh session
and corrupt disk entry counted as a miss.

## Out of scope / remaining gaps

- Batched suffix prefill (a `start_pos` API in the model); the suffix uses the
  existing decode fallback.
- Per-scope disk quotas and disk reclamation/GC.
- Exact-match logits reuse.
- Wiring on the teacher `Gemma4Teacher` path, the GPU skeleton path, and the
  `serve` request handler (all warn or remain full prefill; they do not use the
  prefix cache yet).
- Large weight files are keyed by metadata (path/name/len/mtime), not content
  hash; small configs/LoRA/test files include content.
