# L1 tool-prefix KV cache

`infer --prefix-cache <dir>` now understands agentic tool definitions. A causal
KV snapshot is only valid for a context that starts at position 0, so FerrisRes
does not try to reuse an arbitrary tool block. It reuses a **canonical leading
prefix of the tool list**: `system prompt + tools[0..i]`.

This is L1. Overlap that begins in the middle of a tool list is not reused (see
[Limits](#limits)).

The entry point is still `--prefix-cache`; the tool-prefix trie is an internal
extension of the same session. No new cache flag is required. The two request
shaping flags are:

```
--tools <inline-json|path>   # canonical tool definitions
--system-prompt <text>       # plan/system block (optional)
```

When `--tools` is present the prompt is rendered with the `agentic` template
after canonicalisation. Without it, `infer` behaves exactly as before and the
generic per-token prefix cache is used.

The same tool-prefix trie runs on `--device gpu --model-format gguf`: the
snapshot is restored into the CPU-visible f32 `DenseKvCache` (the resident path
keeps its GPU mirror in sync from that cache) and only the changed tail is
projected on Vulkan. Capability reporting is `tool_prefix_cache=true` for both
CPU and Vulkan GGUF.

## Canonical ordering contract (for agentic-loop)

Agentic-loop may canonicalise requests itself, but FerrisRes canonicalises
internally too, so the cache works regardless of the caller's order.

1. Accept a JSON array of definitions, or a single definition object.
2. Rebuild every object with its keys in byte order. Serialisation uses compact
   JSON with `,`/`:` separators (the same `serde_json` bytes the training
   template uses).
3. Sort by `function.name` (or top-level `name` when `function` is absent),
   comparing raw UTF-8 bytes. Do **not** use a locale-aware collation.
4. Tie-break on `id`/`version` (top-level first, then inside `function`), then
   on the full canonical JSON bytes.
5. Render each tool as `<tool>{canonical-json}</tool>` and join lines with `\n`.

A request with the same definitions in a different order therefore produces the
same bytes and the same cache key. The rendered text is byte-identical to the
`Agentic` template's tool block; the template adds one blank line after the
whole list before the conversation, which remains a normal prefill suffix.

## Cache key

`prefix_sha256(system, tools[0..i], model, tokenizer, template)` is a SHA-256
over:

* a domain separator;
* the model artefact fingerprint (path, name, length, mtime — the same
  fingerprint the generic prefix cache uses);
* the tokenizer identity (usually the SHA-256 of `tokenizer.json`);
* the template name (`agentic` for tool requests);
* the principal (`$FERRISRES_PRINCIPAL`, else `$USER`, else unscoped);
* the presence and exact bytes of the system prompt;
* the ordered tool digests (`tool_sha256` of each canonical definition).

A different model, tokenizer, template, principal or system prompt is always a
miss. Tool definitions with the same canonical bytes are always a hit,
regardless of input order.

## Request flow

1. Canonicalise the tools.
2. Render `system + tools[0..i]` for every `i` and tokenise it with the request
   tokenizer. A boundary whose token ids are not an exact prefix of the request
   is skipped (BPE/SentencePiece merge safety); it is never guessed.
3. Probe snapshots from the deepest boundary down.
4. If one matches, restore its per-layer K/V, then run the remaining tool
   boundaries and the conversation suffix as separate `forward_cached` chunks.
   The last token is always run even when the snapshot covers the whole prompt,
   because next-token logits are needed.
5. While running those chunks, capture a snapshot at every newly reached
   boundary for future requests.
6. If a generic per-token prefix already covers the whole tool block (for
   example the same conversation tail was seen before), it wins, because it can
   be longer than the tool boundary.
7. After decoding, the extended prompt+reply is persisted in the generic
   per-token tier as before.

A conversation tail is ordinary suffix prefill: request N+1 with the same tools
and a different user turn restores the tool-prefix snapshot and prefills only
the new tail.

## Storage and eviction

* **Memory tier:** per-layer K/V snapshots, LRU-bounded by
  `--cache-budget-bytes` (default 64 MiB). Every boundary capture inserts a
  snapshot; older ones are evicted until the tier fits.
* **Disk tier:** one file per snapshot, named `<sha256>.ftpk`:
  ```
  magic "FRTPKC01" | key (32 B) | payload length (u64 LE) |
  payload | SHA-256(payload) (32 B)
  ```
  The payload holds a format version, boundary index, the boundary token ids and
  each layer's K/V. Writes go to a uniquely named temporary file and are
  renamed, so readers never see a partial snapshot.
* **Validation:** bad magic, wrong key, bad length, checksum mismatch, old
  format, wrong token ids or a K/V shape mismatch is a clean miss. A corrupt
  file is removed and counted; it never produces a wrong answer.
* **Disk GC:** `ToolPrefixSession::gc_disk()` removes stale temporary files and
  bounds the number of `.ftpk` files (default 512) by oldest mtime. The session
  runs it periodically while writing. Memory eviction never deletes disk files;
  delete the directory to reclaim them immediately.

## Metrics

Each request logs `prefix_cache` with:

* `cached_tokens` — prompt tokens supplied by a cache;
* `prefill_tokens` — prompt tokens that actually ran through the model;
* `tool_prefix_hit_len` — tool-prefix tokens reused;
* `tool_prefix_hit_tools` — number of leading canonical tools covered;
* `source` — `ToolSnapshot`, `TokenPrefix`, `None` or `Unsupported`.

`ToolPrefixSession::stats()` exposes cumulative hits, misses, disk hits/corrupt,
evictions, bytes, persist errors and GC removals. `ToolPromptPrefill` exposes
the same per-request numbers.

## Limits

* **No arbitrary mid-list reuse.** L1 can only share a leading prefix. If two
  requests share tools 3–7 but differ in tool 2, tool 3's K/V depends on a
  different preceding context and cannot be restored. The cache will still
  reuse the system block and any leading tools before the divergence.
* **L2 (segmented attention)** would be required to reuse an isolated middle
  block by masking/positioning each segment independently. Not implemented.
* **L3 (native tool-ID tokens)** would let a model address tools by stable IDs
  instead of re-rendering their text. Not implemented; it belongs to the native
  model path, not a text-template cache.
* Only the dense-LLaMA GGUF path (`--config minicpm5-1b` on a compatible GGUF)
  has the incremental KV path. Other architectures keep the full recompute and
  log `prefix_cache_unsupported`.
* The cache is per-principal. A principal change is a miss, never shared
  memory.
* Model invalidation uses path/name/length/mtime, not a content hash.
* Tokenizer/template/stop-set changes are part of the key and invalidate
  entries.
* If a tokenizer merges across a tool boundary, that boundary is skipped. A
  shallower boundary usually still matches.

## Tests and benchmark

Module tests in `src/inference/tool_prefix_cache.rs` cover:

* two requests with different tool subsets sharing a canonical leading prefix:
  the second prefills fewer tokens and matches a full prefill;
* different input order produces identical canonical bytes and keys;
* middle-only overlap does not reuse a tool boundary;
* key stability and identity misses (model/tokenizer/template/principal);
* corrupt/missing disk files;
* LRU budget eviction and bounded disk GC with stale temp files;
* a conversation tail after the tool prefix reusing the tool-prefix K/V.

`cargo run --release --example tool_prefix_cache_bench` runs MiniCPM5 with two
ten-tool requests sharing eight leading canonical tools and reports prefill
tokens, prefill time and the logit delta against a full prefill.
