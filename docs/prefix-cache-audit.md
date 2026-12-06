# Prefix-cache audit and deferred plan

Status: **audit, 2026-12-06.** Nothing here is implemented. An agentic-loop
workload is a large, mostly stable prefix (system prompt, tool schemas, persona)
followed by a growing conversation, so a cache that only stores whole prompts
reuses almost nothing across sessions. The audit below was done against this
branch (`int/prefix-kv`, `b203d32`); line numbers are from it.

## What the cache does today

- **Unit:** one `KvSnapshot` of a `ModelKVCache` at one exact token-prefix
  length - per-layer K/V (f32), block running sums, PLE prefix, token ids and
  KV-sharing sources (`src/inference/prefix_kv_cache.rs:147-218`).
- **Key:** SHA-256 over a domain tag, model fingerprint, tokenizer version,
  principal scope, and the exact token ids and length (`:573-611`). The model
  fingerprint is file metadata (path, name, length, mtime), not content
  (`src/inference/prefix_cache_wiring.rs:125-144`).
- **Granularity:** lookup scans every length from `n-1` down to 1 and takes the
  longest match (`:460-490`). The only insertion is the **full prompt** after
  prefill (`prefix_cache_wiring.rs:817`). No intermediate boundary is stored.
- **Invalidation:** a token change at position *i* kills every length above
  *i*; a different principal, model fingerprint or tokenizer is a total miss.
- **Eviction:** in-memory LRU (`prefix_kv_cache.rs:613-634`); disk entries are
  never evicted (`:639-742`). Default budget 64 MiB.
- **Users:** the `infer` CLI only. The API server does not use it.

## Findings

1. **No cross-session reuse.** A new session sharing system prompt and tools
   has no entry at the shared boundary, so it is a full miss. This is the
   biggest loss for an agent-only workload.
2. **A miss can be slower than no cache.** The suffix runs through
   `forward_decode` token by token (`prefix_kv_cache.rs:811`), and an entry
   over the budget self-evicts, after which the wiring recomputes the whole
   prefill (`prefix_cache_wiring.rs:98-108`).
3. **Every hit pays two full snapshot clones** (`prefix_kv_cache.rs:163-189`,
   `:817`; `prefix_cache_wiring.rs:93-108`).
4. **Generated tokens are never stored**, so each turn re-prefills the
   previous reply.
5. **Exact-match retries miss** by design (`prefix_kv_cache.rs:429-458`).
6. **Unbounded disk growth:** one full snapshot per turn, nothing deleted.
   At about 105 KiB/token for E2B, 100 turns reaching 30k tokens is roughly
   150 GB. The write is synchronous on the request path (`:669`).
7. **No pinning:** the LRU can evict the shared stable prefix between hits.
8. **No compression:** snapshots are f32 although TurboQuant KV exists.
9. **Fingerprint gaps:** `--moe-experts` and `--lora-path` change weights
   after the fingerprint is computed (`src/main.rs:996`, `:1035` vs
   `:1073-1080`), so KV from different weights can be reused.
10. **Principal is process-global** from the environment
    (`prefix_cache_wiring.rs:148-152`), which a multi-tenant server cannot
    express.

## Deferred plan, ranked

Effort: S <= 1 day, M = 2-5 days, L = 1-2 weeks. None of this blocks training;
it is inference-side work that can happen while a training run is going.

| # | improvement | why | effort |
|---|---|---|---|
| 1 | Insert and pin stable-segment entries (system, tools, persona) at caller-supplied boundaries; warm them once per (model, tokenizer, principal) | cross-session reuse is currently zero; removes the dominant time-to-first-token and limits a tool edit to the edited segment | S-M |
| 2 | Fix the miss path: batched suffix prefill, reuse the cache returned by prefill instead of restoring a second clone, handle exact match, skip the double prefill when over budget | every cold request decodes token by token; over-budget entries prefill twice | S-M |
| 3 | Wire `PrefixSession` into `serve` with a per-request principal | a long-lived process is where the multi-entry LRU pays; the server ignores the cache today | M-L |
| 4 | Disk lifecycle: quota and GC, checkpoint-only retention, snapshot compression | prevents the O(n^2) growth above and makes the memory tier usable | S-M |
| 5 | Store post-decode KV; include LoRA/MoE in the fingerprint | each turn re-prefills the previous reply; the gap can silently reuse wrong KV | S |

## Why a higher-level cache, and what it should be

A warm stable segment of 5-20k tokens is the dominant cost of every new
session. The right shape is a **segment index over the existing token-exact
cache**, not a second key namespace: a key like (system prompt hash, toolset
hash, persona) finds a candidate snapshot, and the exact token ids are still
verified before use. The KV of a prefix is causally independent of what
follows, so one segment snapshot serves every continuation.

Risks to design for: a hand-rolled hash that misses a schema change (verify
tokens, not just the hash); principal leakage (a KV snapshot is the prompt,
the disk format is plaintext today, and scope is process-global); disk use
(about 105 KiB/token per segment, per principal, per version, with no quota
yet); and position shift, since a longer soul or tool block moves every later
segment and only the token-exact key encodes start position.

## Verified vs estimated

Verified in code: every line reference above, the key contents, the
full-prompt-only insertion, the CLI-only wiring, the server bypass, the
plaintext checksummed disk format, and the fingerprint gaps.

Estimated by calculation from the model dimensions: the ~105 KiB/token figure,
the disk projections, and the effort labels.
