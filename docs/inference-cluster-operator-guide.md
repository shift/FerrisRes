# Inference Cluster Operator Guide (Phase 1)

This is the operational companion to
[`adr-inference-cluster.md`](adr-inference-cluster.md). Phase 1 routes whole
requests across heterogeneous nodes; it does not shard a model.

## Build

```bash
nix develop
cargo build --release --bin ferrisres
```

The binary contains both roles:

```bash
ferrisres cluster controller --listen 0.0.0.0:8090 --token "$FERRISRES_CLUSTER_TOKEN"
ferrisres cluster node \
  --controller http://127.0.0.1:8090 \
  --listen 0.0.0.0:8091 \
  --advertise http://127.0.0.1:8091 \
  --backend auto \
  --threads 4 \
  --model-path /tmp/minicpm5_full.gguf \
  --model-id minicpm5-1b \
  --model-format gguf \
  --model-config minicpm5-1b \
  --quant q4_k \
  --tokenizer /tmp/tok_openbmb_MiniCPM5-1B.json
```

`--backend` is `auto`, `cpu`, or `vulkan`:

- `cpu` always runs the CPU probe;
- `vulkan` requires a usable adapter and refuses to fall back silently;
- `auto` probes both and selects Vulkan only when its measured micro-kernel
  score is strictly higher than CPU's.

The node starts the existing `ferrisres serve` command as a loopback child and
forwards `/v1/*` to it. `--threads` is exported as `RAYON_NUM_THREADS` and
recorded in the probe controls.

## Controller policy file

`--config` accepts JSON. All fields are optional.

```json
{
  "listen": "0.0.0.0:8090",
  "token": "replace-me",
  "heartbeat_timeout_ms": 30000,
  "request_timeout_ms": 120000,
  "max_body_bytes": 8388608,
  "max_failover_attempts": 3,
  "default_model": "minicpm5-1b"
}
```

Command-line `--listen` and `--token` override the file. `$FERRISRES_CLUSTER_TOKEN`
is used when `--token` is omitted; the same token must be given to every node
and client.

## Registering and inspecting

Registration and heartbeats are normally automatic, but every endpoint is
plain JSON:

```bash
TOKEN=replace-me
curl -s http://127.0.0.1:8090/health
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8090/cluster/nodes | jq
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8091/node/inventory | jq
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8091/node/benchmark | jq
```

A direct placement query is useful when debugging why a request went where it
did:

```bash
curl -s -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  http://127.0.0.1:8090/cluster/place \
  -d '{
        "request_id": "debug-1",
        "model_id": "minicpm5-1b",
        "required_capabilities": ["kv_cache"],
        "prompt_tokens": 512,
        "max_tokens": 128
      }' | jq
```

The response contains `node_id`, `backend`, `score`, and a `breakdown` with
throughput, cache, memory, queue and RTT multipliers. `reason` is written for
logs.

To see which nodes still need an artifact before a rollout:

```bash
curl -s -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  http://127.0.0.1:8090/cluster/prefetch \
  -d '{"models":[
        {"id":"minicpm5-1b","sha256":"<sha>","size_bytes":688065920,
         "format":"gguf","quant":"q4_k","architecture":"llama",
         "tokenizer_sha256":"<tok-sha>","precision":"f32",
         "required":["kv_cache"]}
      ]}' | jq
```

Phase 1 returns the prefetch plan; it does not copy artifact bytes.

## OpenAI-compatible routing

Clients call the controller exactly like a normal FerrisRes server:

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -H "X-Request-Id: demo-request-1" \
  -d '{
        "model": "minicpm5-1b",
        "messages": [{"role":"user","content":"What is two plus two?"}],
        "max_tokens": 32,
        "temperature": 0
      }'
```

Routing headers:

| Header | Purpose |
|---|---|
| `X-Request-Id` | Idempotency key; repeat returns the cached first success |
| `X-FerrisRes-Require` | Extra capabilities, e.g. `moe,tool_prefix_cache` |
| `X-FerrisRes-Prefix-Key` | Prefix-cache warmth key |
| `X-FerrisRes-Tool-Prefix-Key` | Tool-prefix-cache warmth key |

Inspect `X-FerrisRes-Node` and `X-FerrisRes-Backend` in the response to see the
placement decision.

Streaming requests are accepted and return a valid SSE body. The controller
currently buffers the SSE response before forwarding it, so token timing is not
preserved end-to-end.

## Capability failures

These are intentional, not 500s:

```bash
# No node has this model (or the bytes drifted).
409 {"code":"missingmodel", ...}

# The model exists but no backend advertises every required capability.
422 {"code":"capabilitymismatch", ...}
```

Use `GET /cluster/nodes` and `GET /node/inventory` to compare advertised
capabilities per backend. A node can be fast and still be rejected; that is the
point of the hard filter.

## Two-node local validation

The repository's optional validation uses two node processes with different
thread counts against the same artifact:

```bash
# Terminal 1
ferrisres cluster controller --listen 127.0.0.1:8090 --token test-token

# Terminal 2: one thread
ferrisres cluster node --controller http://127.0.0.1:8090 \
  --listen 127.0.0.1:8091 --advertise http://127.0.0.1:8091 \
  --backend cpu --threads 1 --token test-token --node-id node-1t \
  --model-path /tmp/minicpm5_full.gguf --model-id minicpm5-1b \
  --model-format gguf --model-config minicpm5-1b --quant q4_k \
  --tokenizer /tmp/tok_openbmb_MiniCPM5-1B.json

# Terminal 3: four threads
ferrisres cluster node --controller http://127.0.0.1:8090 \
  --listen 127.0.0.1:8092 --advertise http://127.0.0.1:8092 \
  --backend cpu --threads 4 --token test-token --node-id node-4t \
  --model-path /tmp/minicpm5_full.gguf --model-id minicpm5-1b \
  --model-format gguf --model-config minicpm5-1b --quant q4_k \
  --tokenizer /tmp/tok_openbmb_MiniCPM5-1B.json
```

After the probe heartbeats arrive, `GET /cluster/nodes` shows both nodes'
decode rates. A request with `model: minicpm5-1b` should be routed to whichever
node has the higher measured score for the request shape; inspect
`X-FerrisRes-Node`. The service is deliberately not pinned to the 4-thread node
when its measured score is not better.

A second physical machine (`gw`, 6-core CPU) can run the same node command with
`--advertise http://<gw-ip>:<port>` and the controller's URL. Keep the token and
artifact hash identical; if the bytes differ, placement correctly reports
`missing_model` instead of mixing models.

## Security checklist

- Set a non-empty token on the controller and every node.
- Bind controller and nodes to a trusted interface; the token is not TLS.
- Keep `max_body_bytes` and `request_timeout_ms` bounded.
- Do not expose `/cluster/benchmark` to untrusted clients; ticket validation
  stops replay, not a lying node.
- Verify `PROBE_VERSION` in `/health` after upgrading; old vectors are rejected
  and nodes re-probe on the next requested heartbeat.

## Troubleshooting

| Symptom | Check |
|---|---|
| `missing_model` | `/cluster/nodes` model ids and sha256; node may still be loading |
| `capability_mismatch` | `/node/inventory` per-backend capabilities; add the feature or a capable node |
| Node never chosen | benchmark vector present? probe version current? heartbeat fresh? |
| Both nodes equal | compare `breakdown` in `/cluster/place`; queue/RTT can decide a tie |
| Vulkan node refused at startup | no usable adapter; run `ferrisres devices` and check drivers |
| Slow controller response | streaming is buffered; large prompts still pay node TTFT |

## Recorded local validation (2026-12-07)

Two release-build node processes on one `Intel i5-6500T` (4 cores, 15 GiB),
same artifact `/tmp/minicpm5_full.gguf` (sha256 `81b64d05…`), one backend
(`cpu`), differing only in `--threads`. The standardized probe used
`temperature=0`, one warmup and three measured requests.

| node | threads | prefill tok/s | decode tok/s | TTFT ms | serve peak RSS |
|---|---:|---:|---:|---:|---:|
| `node-1t` | 1 | 4.33 | 3.27 | 4154 | 697,782,272 B (~665 MiB) |
| `node-4t` | 4 | 11.33 | 7.62 | 1589 | 698,015,744 B (~666 MiB) |

`POST /cluster/place` selected `node-4t` with 10.52 tok/s end-to-end for a
128-prompt / 24-decode request. `POST /v1/chat/completions` returned
`X-FerrisRes-Node: node-4t` and `X-FerrisRes-Backend: cpu`. Repeating the same
`X-Request-Id` returned the cached body in ~12 ms instead of re-running the
model. An unknown model returned HTTP 409 with code `missing_model`.

## Limits

- No cross-node tensor/pipeline sharding, NCCL, or CUDA IPC.
- A model must fit entirely on one node.
- Automatic artifact replication is not implemented; `missing_models()` reports
  the prefetch set for an external operator/tool.
- Vulkan micro-kernel success does not prove every model feature on Vulkan;
  advertise only measured capabilities per backend.
