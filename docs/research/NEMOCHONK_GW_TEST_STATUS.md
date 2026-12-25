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

## RAG + host-owned nested learning (gw)
- Added `--rag-file/--rag-top-k` for paragraph retrieval via `RagStore` sparse
  TF-IDF search, prepended as a RAG prompt before inference.
- Host-only RAG check (`"What is the FerrisRes validation codename?"`,
  `--rag-top-k 1`, 8 tokens): retrieved `doc-0` (score=1.0524, 50 chars) and
  generated ` BLUE-LANTERN` (then extra text), prompt=52 tokens,
  prefill=128.84s, decode=145.29s, peak RSS=12099 MiB.
- Added `--nested-learn-file/--nested-learn-tokens/--nested-alpha-candidates`
  and `--nested-adapter-in/--nested-adapter-out`. Calibration runs a host-only
  pass to collect layer-averaged HC stream-0 targets, a nested pass for the
  corresponding text prefixes, fits a ridge-regression projection (dual kernel
  form, `N x N` solve) from nested to host stream-0 space, then scores alpha
  candidates by host next-token NLL.
- Calibration on 8 tokens (ridge projection to layer-averaged HC stream-0,
  small alpha candidates) took 143.10s:
  `host_only_nll=8.3131`, candidates
  `[(0.001,8.4004),(0.0025,8.3254),(0.005,8.2290),(0.01,8.2002),(0.02,8.1906),(0.05,8.2684)]`.
  Learned `alpha=0.020` (lower NLL than host-only on this set) and saved adapter
  (4,718,592 projection values, 3072x1536).
- Nested + RAG generation with the learned adapter (8-token run): prompt=52
  tokens, prefill=127.93s, decode=149.73s (0.05 tok/s including prefill),
  peak RSS=12505 MiB, nested rate ~0.2s/token. Output:
  `The FerrisRes validation codename is` (coherent, changed from host-only
  ` BLUE-LANTERN`; the 8-token cap ended before the codename).
- Adapter reload check (`--nested-adapter-in`, 14 tokens): logged
  `loaded nested adapter=... alpha=0.020 projection=3072x1536`; generated
  `The FerrisRes validation codename is BLUE-LANTERN. Retrie`
  (14 tokens, decode=159.10s, peak RSS=11138 MiB). Adapter save/load round-trip
  is verified on real weights.
- **Verified negative (initial bridge):** calibration that projected nested
  hidden states directly to final host hidden (candidates 0.05..1.0, with the
  nested-tokenizer re-encoding fix already in place) scored every positive alpha
  worse than host-only NLL (`8.3131`) and drove alpha to `0.0`. Because host
  token IDs are not valid in the nested 130560 vocab and re-encoding was active,
  this is a fair negative for that bridge rather than a token-ID artifact: on
  that calibration set, under projection+alpha into stream 0, the nested
  contribution did not help that bridge and the gate rejected the blend. It does
  not verify absorption, usefulness, or that the nested direction is dead; it
  localizes the open problem to the bridge/injection.
- Switching the projection target to layer-averaged HC stream-0 and testing
  smaller alphas produced the small positive NLL delta above (one 8-token set).
  This is promising but not evidence of absorption or distillation, and it is
  not yet validated across a broader set.
- **Implemented-and-ran:** foreign MiniCPM5-1B is an attachable side branch;
  host-owned projection (1536→3072) + alpha into HC stream 0 per block;
  nested-tokenizer re-encoding; calibration scores host NLL and gates alpha.
- **Acceptance criteria / not implemented:** host-side distillation;
  subsumption-drop test; reversible removal. These are targets, not facts.
- **Hypotheses (not claims):** whether a projected linear blend is expressive
  enough for cross-architecture hidden-state alignment or needs cross-attention
  (CALM); whether per-block stream-0 injection is the right locus or the signal
  is washed out by the host residual stream; whether nested hidden states on
  re-encoded host text carry transferable signal for this host objective.
- Honest present-tense claim: a pluggable side expert under a stable host-owned
  bridge, with calibration that can reject a harmful blend. The foreign model
  is an attachable side expert under the host bridge, not a native MoE expert
  slot.
- Nested tokenizer fix: host tokens (Tekken vocab 262144) are no longer passed
  directly to MiniCPM5 (vocab 130560). The host decodes the token prefix to text
  and the nested model re-encodes it with its own tokenizer before cached
  forward; `NestedModel::forward_text` is the new hook.

## Merged-main gw re-verification (2026-12-24)
Fresh binary built from `main` (`ff423d32`) deployed to gw
(`sha256 0579ad5571a87ea16d94fe1f2c61f4f019a74cb4eb54b0aeb3936bcf7b7afc76`);
all runs serial, deterministic (`--temperature 0.0`):
- Host-only + RAG (`--rag-file /home/shift/nemochonk_rag.txt --rag-top-k 1`,
  10 tokens): retrieved `doc-0` score=1.0524; output
  ` BLUE-LANTERN\n\nRetrieved context:\n\n[`, prefill=79.87s, decode=99.65s,
  peak RSS=12165 MiB.
- Fresh nested calibration (8 tokens, `--nested-alpha-candidates
  0.001,0.0025,0.005,0.01,0.02,0.05`, `--nested-adapter-out
  /home/shift/nemochonk_adapter_verify.bin`): reproduced earlier numbers
  exactly — `alpha=0.020`, `host_only_nll=8.3131`, candidate NLLs
  `0.0→8.3131, 0.001→8.4004, 0.0025→8.3254, 0.005→8.2290, 0.01→8.2002,
  0.02→8.1906, 0.05→8.2684` (144.06s), saved 4,718,592 values.
- Nested + RAG generation reloading that saved adapter
  (`--nested-adapter-in`, 14 tokens): logged
  `alpha=0.020 projection=3072x1536`; output
  `The FerrisRes validation codename is BLUE-LANTERN.\n\nRetrie`
  (prefill=123.84s, decode=159.84s, peak RSS=11138 MiB).
- Gate rejection check (same 8-token calibration with
  `--nested-alpha-candidates 0.5,1.0`): `alpha=0.000`,
  `host_only_nll=8.3131`, candidate NLLs `0.5→8.9191, 1.0→8.9601` (78.61s);
  saved adapter has `alpha=0.000`.
- Broader 16-token calibration on the 4-paragraph
  `/home/shift/nemochonk_calib_broad.txt` (candidates
  `0.001,0.0025,0.005,0.01,0.02,0.05`; 288.27 s): selected `alpha=0.050`,
  `host_only_nll=8.0805`, candidates `0.0→8.0805, 0.001→8.1346,
  0.0025→8.1344, 0.005→8.0129, 0.01→8.0141, 0.02→8.1335, 0.05→8.0086`;
  saved `/home/shift/nemochonk_adapter_broad16.bin`. The NLL gain on this
  single broader set is small (~0.072) and several candidates were still worse
  than host-only; this remains short-set evidence, not distillation or
  absorption.
- Standalone MiniCPM5-1B + RAG (no NemoChonk) was measured separately on gw;
  see `docs/performance-this-host.md` for the no-RAG/top-1/top-2 table and the
  single-token matmul tail-tile fix it exposed.
This re-verifies the merged host bridge, calibration, adapter save/load, RAG
path, and alpha NLL gate on real weights; the scope caveats above still apply
(single short calibration set, no distillation or subsumption-drop evidence).

## Synthetic tiny-model tests
`cargo test --lib tiny_synthetic -- --nocapture` — 4 passed:
1. `tiny_synthetic_host_forward_and_cache_incremental_equivalence`: finite
   deterministic logits; chunked `forward_logits_cached` matches full prefill
   bit-for-bit; `cache.reset()` restores fresh behaviour.
2. `tiny_synthetic_nested_alpha_projection_and_swap`: alpha 0 exact host
   equality/no nested calls, alpha 0.5/1 differ and call nested on growing
   prefixes, alpha clamping, projection mutation, `swap_nested` projection
   resize, `clear_nested` host-only restore.
3. `tiny_synthetic_nested_calibration_learns_adapter`: calibration returns a
   finite NLL report, fits the projection, selects an alpha in range, and the
   saved adapter round-trips through `apply_nested_adapter`.
4. `tiny_synthetic_indexer_dense_and_sparse_paths`: with synthetic
   `indexer.top_k=2`, prefixes <= top_k match dense top_k=2048 logits exactly;
   longer prefixes differ; sparse path deterministic and incremental-cache
   equivalent.

## Remaining gaps
1. Reference logits comparison vs upstream llama.cpp unavailable: installed
   `llama-cli` fails with `unknown model architecture: 'nemochonk'`; reference
   build/GPU environment not available on gw.
2. Real long-context (>2048 tokens) sparse indexer path: exercised on real
   gw hardware with release binary (prompt_tokens=3007 from 15KB text, and
   prompt_tokens=2104 from 10.5KB text, both > indexer_top_k=2048; sparse
   select_indexer_top_k path activated during prefill). **Measured per-token
   cost (2026-12-25, gw, release binary, FERRISRES_PROFILE=1):** a 2104-token
   prompt (56 sparse tokens past the 2048 boundary) consumed **>266 CPU
   minutes (~4.4 h of CPU time at ~5.2 cores, ~40 min wall) and still had not
   finished step-0 prefill** when killed; per-sparse-token cost is therefore
   on the order of minutes of CPU time per token, versus sub-second for the
   dense region. Root cause is structural: `select_indexer_top_k` scores the
   query against *all* cached positions (O(seq_len × idx_dim) per attention
   layer per token) and then attention still runs over top_k=2048 keys — at
   seq_len ≈ top_k the sparse path is pure added overhead with no attention
   savings; it only pays off at much larger contexts. A precise dense-baseline
   comparison run is still pending (a 2040-token attempt tokenized to 2049,
   itself crossing the threshold).
3. Nested calibration learns only host projection/alpha from short text;
   there is no host distillation, measured-subsumption drop, or reversible
   removal test yet. The stream-0 target variant reduced calibration NLL on one
   8-token set (8.313 -> 8.191) and stayed coherent through 14 tokens on adapter
   reload, but broad multi-example evaluation is pending, and the initial
   direct-to-host-hidden bridge was a verified negative (alpha 0.0).
4. `"Hi"` host prompt earlier produced odd Turkish-like repetition; likely
   prompt/chat-template or base-model behaviour, not reproduced with
   `"The capital of France is"`. Reproduced 2026-12-24 on gw: with prompt
   `"Hi"` and 6 greedy tokens the model echoes the chat template
   (`Hi\nuser: Hi\nassistant: Hi\nuser:...`) instead of a plain response; with
   an explicit question prompt (`"The capital of France is"`, 12 tokens) it
   produces coherent English. This is a prompt/chat-template quirk of the
   raw-text prompt path, not a base-model non-English bias. Unresolved.
