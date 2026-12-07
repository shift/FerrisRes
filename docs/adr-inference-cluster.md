# ADR: Phase-1 Heterogeneous Inference Cluster

**Status**: Accepted (phase 1)
**Date**: 2026-12-07
**Scope**: request-level routing, benchmark-driven placement, capability and
cache alignment. **Not** cross-node layer sharding.

## Context

FerrisRes runs the same model code on CPUs and on Vulkan/wgpu devices. The
product rule is that CPU and Vulkan are two implementations of one capability
set: whatever the engine does on one backend it should be able to do on the
other, and placement should choose the implementation that is measured faster
for the request at hand.

Before this decision there was no way to:

- describe what a node can do **per backend** rather than per machine;
- distinguish "this node is fast" from "this node can run this model at all";
- route a request away from a node that lacks a required feature;
- prevent stale or self-reported benchmark numbers from driving placement;
- keep model and cache identity aligned across nodes.

The existing `compute::distributed` and `compute::transport` modules describe
tensor/pipeline sharding, but they are not wired into inference. Phase 1
deliberately does not change that.

## Decision

1. Model **capabilities are per backend**. A node advertises
   `cpu: [..]` and `vulkan: [..]` as independent sets. There is no implicit
   parity: a node may have `kv_cache, moe` on Vulkan and only `kv_cache` on CPU.
2. Every workload declares required capabilities. The controller applies them
   as a **hard filter** before scoring. A node that lacks one is never chosen,
   however fast it is.
3. A node's numbers are accepted only after a **controller-issued probe
   ticket** and a matching `PROBE_VERSION`. Self-reported or replayed scores
   are rejected.
4. Placement score is, in order: measured end-to-end throughput for the
   request's model and context shape, then cache warmth, memory headroom,
   queue depth and network RTT. Ties break deterministically.
5. Models and caches are content-addressed. A node missing an artifact returns
   a clear `missing_model` result; a matching id with different bytes is also
   `missing_model` (manifest drift), never a cache hit.
6. Routing is whole-request. No layer or tensor is split across nodes in this
   phase.

## Architecture

```
                       ┌─────────────────────────────────────────┐
OpenAI client ────────▶│  controller (axum)                      │
                       │  registry · probe tickets · placement   │
                       │  idempotency · failover · OpenAI proxy  │
                       └───────────────┬─────────────────────────┘
                                       │ HTTP (shared token)
                 ┌─────────────────────┼─────────────────────┐
                 ▼                     ▼                     ▼
          ┌─────────────┐       ┌─────────────┐       ┌─────────────┐
          │ node cpu-1  │       │ node vulkan │       │ node cpu-4  │
          │ inventory   │       │ inventory   │       │ inventory   │
          │ benchmark   │       │ benchmark   │       │ benchmark   │
          │ /v1 proxy   │       │ /v1 proxy   │       │ /v1 proxy   │
          └──────┬──────┘       └──────┬──────┘       └──────┬──────┘
                 │ loopback             │                     │
                 ▼                      ▼                     ▼
          ferrisres serve        ferrisres serve       ferrisres serve
          (existing path)        (existing path)       (existing path)
```

The node agent is a supervisor and probe harness, not a second inference
engine. It starts the existing `ferrisres serve` path on a loopback port and
forwards requests to it. Phase 1 keeps the model whole on one node.

## Capability and parity model

`Capability` has three groups:

| Group | Values |
|---|---|
| Container | `gguf`, `safetensors` |
| Architecture | `arch_llama`, `arch_gemma`, `arch_qwen`, `arch_minicpm`, `arch_moe`, `arch_ssm` |
| Quant | `quant_f32`, `quant_f16`, `quant_q8_0`, `quant_q4_k`, `quant_q4_0`, `quant_ternary` |
| Feature | `kv_cache`, `prefix_cache`, `tool_prefix_cache`, `mtp`, `moe`, `ssm`, `qsa`, `ple`, `lora`, `speculative` |

A `ModelManifest` derives container/architecture/quant capabilities from its
identity fields and adds explicit feature requirements. A `BackendProfile`
contains that backend's measured capability set. Placement intersects the
manifest's requirement with the request's requirement and asks each backend
separately whether it is a superset.

Example — the same node can be asymmetric:

```json
{
  "backends": [
    { "backend": "cpu",    "capabilities": ["gguf","arch_llama","quant_q4_k","kv_cache","prefix_cache","moe"] },
    { "backend": "vulkan", "capabilities": ["gguf","arch_llama","quant_q4_k","kv_cache","moe"] }
  ]
}
```

A request needing `prefix_cache` cannot be placed on the Vulkan backend above.
It may still run on CPU on the same machine.

## Manifest identity

`ModelManifest` is content-addressed:

- `sha256` of the model file (streamed; size is not bounded by RAM);
- `size_bytes`;
- `format`, `quant`, `architecture`, `precision`;
- `tokenizer_sha256`.

`ModelManifest::same_artifact` compares the bytes and the tokenizer/precision
identity. A node with the same logical id but different bytes is drift. The
controller reports `missing_model` (HTTP 409) rather than sending the request
to a node that will fail or, worse, answer from a different model.

## Standardized probe

`PROBE_VERSION` is `1`; the controller rejects any other version.

Controls recorded with every vector:

- `temperature = 0`, fixed seed;
- one discarded warmup (configurable), median of N measured iterations;
- threads, quant, engine flags, model config, precision;
- prompt length and max tokens.

Measured fields:

| Field | Meaning |
|---|---|
| `prefill_tokens_per_sec` | Prompt processing rate from TTFT |
| `decode_tokens_per_sec` | Post-TTFT generation rate |
| `ttft_ms` | Time to first streamed token |
| `peak_rss_bytes` | Peak resident set of the probing process |
| `kv_bytes_per_token` | Derived from the preset's layer/KV dimensions and precision |
| `micro.matmul_gflops` | Dense f32 matmul on the selected backend |
| `micro.memory_gib_s` | Local streaming memory bandwidth (CPU) |
| `capabilities` | Features the probe exercised successfully on this backend |

If the model is not present, the node still probes micro-kernels and reports
the model fields as zero. It never invents a model score. The node then fails
placement with `missing_model` until the artifact is available.

`--backend auto` probes CPU and Vulkan and selects Vulkan **only** when its
measured micro-kernel score is strictly higher. `--backend cpu` and
`--backend vulkan` are explicit; requesting Vulkan without a usable adapter is
an error, not a silent CPU run.

## Placement policy

1. **Hard filters**
   - node healthy and heartbeat within `heartbeat_timeout_ms`;
   - not in the failover exclusion list;
   - model id present; if the request names a `sha256`, it must match;
   - the backend's capabilities must be a superset of the manifest's plus the
     request's required capabilities;
   - expected context must fit `max_context_tokens`;
   - `model_bytes + kv_bytes_per_token × context` must fit the backend's
     memory.
2. **Per-node best backend**
   - every passing backend is scored separately;
   - a node is represented by its best passing backend only.
3. **Score**

   ```
   compute_prompt = prompt_tokens - warm_prefix_tokens
   seconds        = compute_prompt / prefill_tok_s + max_tokens / decode_tok_s
   throughput     = (prompt_tokens + max_tokens) / seconds

   score = throughput
         × (1 + 0.25 × warm_prefix_tokens / prompt_tokens)
         × (0.8 + 0.2 × memory_headroom)
         × 1 / (1 + 0.5 × queue_depth)
         × 1 / (1 + rtt_ms / 1000)
   ```

   Warm tokens reduce prefill time but still count as useful work. Cache
   warmth is only claimed when the node advertised a matching prefix or
   tool-prefix key and a warm token count. RTT is observed by the controller
   during registration (a timed `/health` call), not self-reported.
4. **Tie-break** (deterministic): score descending using `f64::total_cmp`,
   queue depth ascending, node id ascending, backend rank (CPU before Vulkan
   only at an exact tie). A Vulkan backend with a strictly better score wins.

Placement errors are explicit and machine-readable:

| Code | HTTP | Meaning |
|---|---|---|
| `missing_model` | 409 | No live node has the artifact (or bytes drift) |
| `capability_mismatch` | 422 | Model exists, but no backend has every required capability |
| `context_too_long` | 413 | Context exceeds every candidate's limit |
| `insufficient_memory` | 418/507 | Model + KV cannot fit |
| `no_healthy_node` | 503 | Every candidate is stale/unhealthy |
| `invalid_request` | 400 | Zero-length or malformed placement request |

## Endpoints

### Controller

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Controller liveness, node counts, probe version |
| `POST` | `/cluster/register` | Register a node, return a probe ticket |
| `POST` | `/cluster/heartbeat` | Update queue/inventory/cache; may request a probe |
| `POST` | `/cluster/benchmark` | Submit a probe vector; ticket + version checked |
| `GET` | `/cluster/nodes` | Registered node snapshots |
| `POST` | `/cluster/place` | Pure placement decision for a workload |
| `POST` | `/cluster/prefetch` | Per-node list of missing desired artifacts |
| `GET` | `/v1/models` | Aggregated model ids across nodes |
| `POST` | `/v1/chat/completions` | Place, proxy, cache by request id, fail over |
| `POST` | `/v1/completions` | Same for text completions |

The OpenAI proxy reads optional routing headers:

- `X-Request-Id` — idempotency key (generated when absent);
- `X-FerrisRes-Require` — comma-separated extra capabilities;
- `X-FerrisRes-Prefix-Key` — prefix-cache warmth key;
- `X-FerrisRes-Tool-Prefix-Key` — tool-prefix-cache warmth key.

The response carries `X-FerrisRes-Node`, `X-FerrisRes-Backend`, and
`X-Request-Id`.

### Node

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Node liveness, backend, queue depth |
| `GET` | `/node/inventory` | Manifests, per-backend capabilities, cache entries |
| `GET` | `/node/benchmark` | Last benchmark vector |
| `POST` | `/node/benchmark` | Run the probe now |
| `GET` | `/v1/models` | Local model list |
| `POST` | `/v1/chat/completions` | Forward to the existing serve child |
| `POST` | `/v1/completions` | Forward to the existing serve child |

## Failover and idempotency

- The controller attempts at most `max_failover_attempts` nodes. A node that
  times out, returns 5xx, or cannot be reached is excluded and the request is
  re-placed on the next best **capability-compatible** node.
- `X-Request-Id` is recorded with the first successful response. Repeating the
  same id returns the cached response (bounded LRU of 1024 entries), so a
  client retry after a network partition is not run twice.
- 4xx responses from a node are passed through; they are client errors, not
  reasons to try another node.

## Security

- One shared token between controller, nodes and clients. Accepted as
  `Authorization: Bearer <token>` or `X-FerrisRes-Token`.
- An empty token disables auth for loopback development only; production
  configurations must set `FERRISRES_CLUSTER_TOKEN`.
- Benchmark submission requires the current ticket issued by the controller.
  Tickets are regenerated on request; stale tickets and old `PROBE_VERSION`
  values are rejected. The controller still treats the ticket as replay
  protection, not remote attestation: a malicious node can lie about numbers it
  measured after receiving a ticket.
- Body size is bounded (`max_body_bytes`, default 8 MiB). Proxy timeouts bound
  node and controller requests. Endpoint URLs must be `http(s)`.
- Nodes are expected to bind their control and proxy endpoints on a trusted
  network or behind a reverse proxy; the shared token is not TLS.

## Explicit limitations

- **No cross-node layer/tensor/pipeline sharding.** A model must fit one node.
  Sharding is a later phase and will use `compute::distributed` and
  `compute::transport`; there is no NCCL or CUDA IPC path.
- The proxy buffers streaming SSE responses before returning them; the client
  receives a valid SSE body, but token-by-token forwarding through the
  controller is not implemented yet.
- The node probes model throughput through the existing `serve` path. For a
  generic model that path currently uses the engine's shared decode path; the
  Vulkan micro-kernel probe proves adapter health but does not by itself prove
  every model feature on Vulkan. Asymmetric capability sets are how that gap is
  reported instead of hidden.
- Benchmark ticket validation stops stale replay, not a lying node. Trusted
  deployment + shared token is the phase-1 boundary.
- Prefetch/replication is exposed as `missing_models()` inventory data; an
  automatic artifact-transfer daemon is not in phase 1.

## Consequences

- Adding a backend means filling in its `BackendProfile` capabilities and
  proving them with the probe. It does not mean editing placement code.
- A faster node that lacks a feature cannot steal work from a slower capable
  node.
- Scores are comparable only within a `PROBE_VERSION`. Changing the probe
  invalidates old vectors by design.
- CPU-only or Vulkan-only clusters work unchanged; a single node with a single
  backend is the trivial case.
