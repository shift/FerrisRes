# NemoChonk-Nano-95B Inference Test — gw (`192.168.1.148`) Status

## Model
- Host: `/home/shift/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf`
  (28,946,523,744 bytes, ~26.95 GB) on gw.
- Nested: `/home/shift/models/MiniCPM5-1B-Q4_K_M.gguf` on gw.
- Local machine only has a truncated copy (8.9 GB) used for header inspection.
- gw: 6-core i5-8400T, 31 GB RAM.

## Build / deploy
- Local `cargo build --bin ferrisres` succeeds (pre-existing warnings only).
- Deployed binary: `scp target/debug/ferrisres 192.168.1.148:/home/shift/ferrisres-cache`.
- gw lacks cargo/rustc; run via:
  `/home/shift/ferris_env/lib/ld.so --library-path /home/shift/ferris_env/lib /home/shift/ferrisres-cache ...`
- Current binary includes mmap loader, GDP SSM, dense MQA + lightning-indexer
  sparse path, latent MoE, dense sqrelu FFN, incremental host cache, and the
  nested model hook.

## Verified on gw (after indexer support added)
Host-only, serial, `FERRISRES_PROFILE=1`:
```
infer --config nemochonk \
  --model-path /home/shift/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf \
  --no-default-persona --prompt "The capital of France is" \
  --max-tokens 6 --temperature 0.0
```
- Output: ` Paris. The capital of France` (6 tokens).
- load=0.81s, peak_rss=7049 MiB, decode=16.57s (0.36 tok/s including prefill).
- 6-token prefill profile: ssm=3.890s, mqa=0.358s, moe=3.501s, dense=0.482s.
- Single-token decode steps ~1.5–1.9s (first step 8.49s includes page faults);
  per-step profile ~ssm=0.62–0.74s, mqa=0.057–0.066s, moe=0.51–0.80s,
  dense=0.08–0.10s. Earlier 1.5–3.8s variance is page/memory pressure.

Nested run (`--nested-model-path ...MiniCPM5-1B... --nested-config
minicpm5-1b --nested-alpha 0.5 --max-tokens 4`):
- load=1.03s, peak_rss=7262 MiB, decode=17.16s (0.23 tok/s), nested
  ~0.191s/token both prefill and decode (cached KV, no prefix recompute).
- Output: `)./$\$\` — expected degradation: host projection and alpha are
  randomly initialised (untrained), so nested blending dominates/distorts.
- Note: two gw runs in parallel contend for 31 GB RAM and slow markedly;
  run serially for timing measurements.

Longer coherent host-only generation (10 tokens, `"Once upon a time, there
was a"`):
- Output: ` man who had a lot of money. He was` (9 prompt tokens, 10 generated).
- decode=46.26s (0.22 tok/s), peak_rss=7819 MiB; per-step ~2.7s (moe ~1.4s)
  in this run, showing host timing variance from page/cache pressure (earlier
  run was ~1.5–1.9s/step). Output quality remains coherent across all 10
  cached decode steps.

## Synthetic tiny-model tests
`cargo test --lib tiny_synthetic -- --nocapture` — 3 passed:
1. `tiny_synthetic_host_forward_and_cache_incremental_equivalence`: finite
   deterministic logits; chunked `forward_logits_cached` matches full prefill
   bit-for-bit; `cache.reset()` restores fresh behaviour.
2. `tiny_synthetic_nested_alpha_projection_and_swap`: alpha 0 exact host
   equality/no nested calls, alpha 0.5/1 differ and call nested on growing
   prefixes, alpha clamping, projection mutation, `swap_nested` projection
   resize, `clear_nested` host-only restore.
3. `tiny_synthetic_indexer_dense_and_sparse_paths`: with synthetic
   `indexer.top_k=2`, prefixes <= top_k match dense top_k=2048 logits exactly;
   longer prefixes differ; sparse path deterministic and incremental-cache
   equivalent.

## Remaining gaps
1. Reference logits comparison vs upstream llama.cpp unavailable: installed
   `llama-cli` fails with `unknown model architecture: 'nemochonk'`; reference
   build/GPU environment not available on gw.
2. Real long-context (>2048 tokens) sparse indexer path only covered by
   synthetic tests so far.
3. Nested host projection/alpha untrained; needs training/initialisation
   strategy before coherent nested output.
4. `"Hi"` host prompt earlier produced odd Turkish-like repetition; likely
   prompt/chat-template or base-model behaviour, not reproduced with
   `"The capital of France is"`; unresolved.
