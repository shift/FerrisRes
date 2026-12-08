# Prefix KV cache on the GGUF (dense-Llama) path

Both entry points accept the same cache:

```sh
# offline
ferrisres infer --model-path <gguf> --model-format gguf --config minicpm5-1b \
  --prefix-cache <dir> [--cache-budget-bytes N]

# OpenAI server
ferrisres serve --model-path <gguf> --model-format gguf --config minicpm5-1b \
  --prefix-cache <dir> [--cache-budget-bytes N]
```

Either path reuses the attention K/V of an unchanged token prefix. It applies
only to the simple dense-Llama stack (MiniCPM5): no sandwich norms, no Q/K/V
norm, no PLE, no shared-KV layers and dense FFNs. Architectures that fall back
to a full recompute keep the `prefix_cache_unsupported` warning.

`--device gpu --model-format gguf` uses the same session and the same on-disk
format. On the Vulkan hybrid path the K/V cache is the CPU-visible f32
`DenseKvCache`. The resident path keeps a GPU mirror but still reads the newly
appended K/V rows back once per forward so that this host snapshot stays
authoritative. A restored snapshot is therefore loaded into the same cache
unchanged, and only the suffix is projected on Vulkan. See
[`vulkan-gguf.md`](vulkan-gguf.md) for the HD 530 measurement and the
0-token-prefill warm hit.

Without `--prefix-cache` nothing is allocated or read: the model still runs one
full `forward_cached` prefill per invocation, exactly as before.

In `serve`, the session lives in the API handler. Generation is already
serialised behind the handler mutex and `spawn_blocking`, so no extra lock is
introduced. The first request on a cold cache logs
`event="prefix_cache" hit=false`, the repeated request logs
`event="prefix_cache" hit=true cached_tokens=<prompt length>
prefill_tokens=0`, and `event="cpu_gen_perf" prefill_ms` drops accordingly.
The same request key is used for streaming and non-streaming chat/completions.

For agentic requests with changing tool definitions, the same session also
reuses a canonical **leading tool prefix**. See
[`tool-prefix-cache.md`](tool-prefix-cache.md) for the ordering contract,
metrics and L1 limits.

## Identity / keying

An entry is keyed by a SHA-256 over:

* the exact token ids, in order;
* the model artefact fingerprint — path, file name, byte length and mtime of
  the GGUF (and the explicit config file, when one is given). Content is not
  hashed, so a rewrite that preserves length and mtime is not detected. This is
  the same fingerprint the native/student prefix cache uses;
* the tokenizer bytes hash (or `simple-tokenizer-v1`), plus the chat template
  name and the resolved stop-string set, so a changed renderer is not a stale
  hit;
* the principal: `$FERRISRES_PRINCIPAL`, else `$USER`, else no scope.

There is no text matching. A different model, tokenizer, template, stop set or
principal is a miss even when the prompt text is identical, and one principal
never reads another principal's entries.

## Matching and reuse

Every entry remembers its exact token ids. A lookup compares the query against
all entries (in memory and on disk) and picks the **longest common token
prefix**, not merely the longest query prefix that happens to have an entry.
That lets turn 2 reuse turn 1's system prompt when the user's question differs.
The restored K/V is truncated to the common prefix; only the suffix is fed
through `forward_cached`.

An exact match also stores the next-token logits, so running the same prompt
twice is a zero-prefill hit. An exact entry without logits (for example one
written after decoding) restores all but the last token and recomputes that one
token. This preserves the next-token answer exactly.

## On-disk format

One file per entry, named `<digest>.frkv`:

```
magic "FRGKVKC1" | key digest (32 B) | payload length (u64 LE) |
payload | SHA-256(payload) (32 B)
```

The payload is `format version (u32)`, prefix length + token ids, scope,
optional next-token logits, then each layer's K/V (`kv_dim` implicit in the
length). Positions are implicit: this stack always processes a contiguous
prefix from position 0, so position `i` is token index `i` and `covered_len` is
the next position.

Writes go to a uniquely named temporary file and are then renamed, so a reader
never sees a partial entry. A reader treats bad magic, a bad length, a checksum
mismatch, an old format version, a digest mismatch or a shape mismatch as a
miss. It never trusts a corrupt file.

## Eviction

`--cache-budget-bytes` (default 64 MiB) bounds the in-memory tier only. Entries
are evicted LRU until the tier fits; evictions are counted in the stats. Disk
files are a second tier and are not removed by memory eviction — delete the
cache directory to reclaim them.

## Limitations and invalidation

* Only the dense-Llama GGUF path (`--config minicpm5-1b` on a compatible GGUF).
  Gemma sandwich/PLE/shared-KV/MoE models still run a full forward per step.
* The cache is per-principal; a principal change is always a miss, not shared
  memory.
* Model invalidation uses path/name/length/mtime (see above), not a content
  hash. If you replace weights in place while preserving both length and mtime,
  delete the cache directory.
* Tokenizer/template/stop-set changes are part of the key and invalidate
  entries automatically.
* An exact prompt hit replays the stored logits. Greedy/sampled decoding then
  proceeds identically, but the logits were captured at prefill time; changing
  sampler settings does not invalidate them.
* Disk usage is not evicted by the byte budget; there is no background GC.
