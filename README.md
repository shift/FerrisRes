# FerrisRes

FerrisRes is a pure-Rust inference and training engine for small language models, built on
[wgpu](https://github.com/gfx-rs/wgpu) (Vulkan, Metal, DX12, WebGPU). It runs GGUF
checkpoints from other ecosystems, trains its own research models natively, and exposes an
agentic tool loop, an OpenAI-style server and a phase-1 inference cluster. There is no
Python or PyTorch in the runtime path.

> **Status: 2026-12-19.** Current release: **v0.3.0-alpha.3** (`.1` and `.2` are also
> published), CI-built with five platform binaries and a `.deb`. This is an alpha: the API
> is not stable. "Verified" below means a real checkpoint was loaded, tokenised and decoded
> **by this build**, with the evidence linked. It is not a claim of parity with llama.cpp,
> and it does not promote presets that have only synthetic tests. The full
> verified / implemented-unverified / blocked split is in
> [`docs/feature-matrix.md`](docs/feature-matrix.md); measured numbers are in
> [`docs/performance-this-host.md`](docs/performance-this-host.md).

## Install

Prebuilt binaries for five platforms and a `.deb` are attached to each
[release](https://github.com/shift/FerrisRes/releases). To build from source:

```bash
nix develop
cargo build --release -p ferrisres
```

The GPU paths need a working Vulkan driver (wgpu also targets Metal, DX12 and
WebGPU); the CPU path needs none. What has actually been verified per device is
in [`docs/hardware-matrix.md`](docs/hardware-matrix.md).

## Verified today

| path | state |
|---|---|
| **MiniCPM5-1B** | verified GGUF decode (Q4_K_M). Greedy `The capital of France is` → ` Paris, a city …`; short-context decode **9.89 tok/s**, prefill **12.94 tok/s**, warm-cache prefill **0.122 s**, peak RSS ~648 MiB on `gw`. |
| **MiniCPM5-2B** | verified GGUF decode (Q4_K_M); peak RSS **1,478,464 KB**. |
| **Qwen2.5-Coder-7B-Instruct** | verified Q6_K GGUF with **Q/K/V projection biases**. Greedy first token **12095** (` Paris`), then ` Paris. The capital of Spain is Madrid. …`. |
| **MiniCPM5-15B-A2.5B MoE** | verified IQ2_S. Greedy output is an **exact match to llama.cpp** (` Paris, which is also the largest city`); **~2.0 prefill / 2.25 decode tok/s**, ~3.1 GiB RSS (llama.cpp: 6.33 / 6.11) on `gw`. |
| **Qwen4-35B-A3B** | **experimental**, IQ2_XXS. **9/11** teacher-forced top-1 vs llama.cpp; **2.9 prefill / 2.8 decode tok/s** at 3.7 GiB RSS. Not exact logits parity. |
| Mixtral 8x7B, Qwen3-30B-A3B | **implemented-unverified.** Mapping and synthetic tests only; no checkpoint was run. **Do not call these supported.** |

### Try the verified GGUF paths

```bash
nix develop
cargo build --release -p ferrisres

# MiniCPM5-1B (also: --config minicpm5-2b for the 2B file)
target/release/ferrisres infer \
  --model-path ~/models/MiniCPM5-1B-Q4_K_M.gguf \
  --model-format gguf --config minicpm5-1b --tokenizer gguf \
  --prompt "The capital of France is" --max-tokens 32 --temperature 0

# Qwen2.5-Coder-7B: Q/K/V biases are part of the verified loader path
target/release/ferrisres infer \
  --model-path ~/models/unsloth-Qwen2.5-Coder-7B-Instruct-Q6_K.gguf \
  --model-format gguf --config qwen2-5-7b --tokenizer gguf \
  --prompt "The capital of France is" --max-tokens 16 --temperature 0

# MiniCPM5-15B-A2.5B MoE (CPU; Vulkan does not cover MoE yet)
target/release/ferrisres infer \
  --model-path ~/models/MiniCPM5-15B-A2.5B-IQ2_S.gguf \
  --model-format gguf --config minicpm5-15b-a2.5b --tokenizer gguf \
  --prompt "The capital of France is" --max-tokens 8 --threads 5 --temperature 0

# Qwen4-35B-A3B experimental path (both shards in one directory name pattern)
target/release/ferrisres infer \
  --model-path ~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --model-format gguf --config qwen4exp \
  --prompt "The capital of France is" --max-tokens 8 --threads 5 --temperature 0
```

The native model (`frs-s`, 111M) is not in the table above because it has no validated
shipping checkpoint yet. What exists is a verified **gate run**: 977 steps, loss
7.87→3.50, 460 tok/s on a T4, MTP + RiRoPE, FRTRAIN1 v6 resume. See
[`docs/model-card-frs-s.md`](docs/model-card-frs-s.md) and
[`docs/research/111m-real-run.md`](docs/research/111m-real-run.md).

## Alpha line (2026-12-19)

Merged since the 2026-12-08 status:

- **Looped depth and MoE on the native model** — `--visits`, `--experts` and
  `--tie-embeddings` are part of the training shape, on CPU and on the wgpu path.
  The GPU trainer checkpoints per visit, which keeps a looped forward inside a
  T4's 16 GB (measured: 9.5 GiB peak at seq 4096, 2 visits, versus an OOM
  without it). The end-to-end Kaggle gate at the full shape is still open (see
  below).
- **Two-process local SGD** — process-per-GPU sharding with weight exchange and
  resume, verified on two physical T4s at seq 2048; the seq-4096 pre-flight has
  not been run. Quota is charged per clock hour, so two cards doing disjoint
  shards is the scheme's main payoff.
- **Pluggable KV backends** — the `--engine` / `--kv-cache` axes described under
  [Runtime backends](#runtime-backends).
- **Architecture and kernel work** — MLA and GHLAT attention, attention/value
  residual, GTA hyper-connections, distilled gradients, Qwen4 MoE wiring, n-gram
  speculative decoding, GGUF export and prefix caching.
- **Corpus and tokenizer** — English/German metadata filters, NFC
  normalisation, line unwrapping, MinHash near-dedupe and a code-aware
  pre-tokenizer.
- **Armor** — the L0–L3 safety stack integrated into the trainer and server.

## What is not done

- Real Mixtral 8x7B and Qwen3-30B-A3B checkpoints (still implemented-unverified).
- The seq-4096 two-T4 pre-flight, and a ≤20-minute Kaggle run with a falling loss at the full looped/MoE shape.
- MTP speculative decoding on the `serve` path (`infer --mtp` works; `serve --mtp` refuses).
- Qwen4 `nextn`/MTP draft head and exact Qwen4 logits parity (currently 9/11 top-1).
- A T4 (discrete-GPU) measurement of the Vulkan resident pipeline.
- Cluster TLS or mTLS; phase 1 trusts the network and the shared token.

## Runtime backends

`--engine auto|agentic|speed|memory` resolves a KV-cache backend, and an explicit
`--kv-cache` always wins: `dense|basic|turboquant|recurrent|hull|two_phase|paged`.
`dense` and `basic` are exact; `turboquant` is 3-bit per group and lossy (9.14× smaller
KV); `recurrent` keeps a recent window plus block summaries; `hull`, `two_phase` and
`paged` are not drop-in KV stores. Lossy backends are never selected by `auto`, and
`--prefix-cache` is refused on backends with no exact position semantics. See
[`docs/adr-pluggable-engine.md`](docs/adr-pluggable-engine.md) and
[`docs/engine-scorecard.md`](docs/engine-scorecard.md).

Alongside the KV axis: the **Vulkan GGUF resident pipeline** (Q4_K/Q6_K/Q8_0/F16/F32,
zero per-layer readbacks), **prefix and tool-prefix caching**, **native MTP speculative
decoding** (`infer --mtp`; `serve --mtp` is not wired), and the **phase-1 inference
cluster** that routes whole OpenAI requests by measured backend capability (no cross-node
sharding).

## Build and test

In the Nix dev shell (see [Install](#install)):

```bash
cargo test
```

Releases are tag-driven; each tag builds the platform binaries and the `.deb` in CI.
`scripts/verify-ferrisres.sh` runs the suite for one commit and posts the `frs/verify`
status **only after that run passes** - a green build is never treated as evidence.

## Serve (OpenAI-compatible)

```bash
# Real GGUF model on loopback (no token needed there)
target/release/ferrisres serve \
  --model-path ~/models/MiniCPM5-1B-Q4_K_M.gguf \
  --model-format gguf --config minicpm5-1b \
  --host 127.0.0.1 --port 8080

# Public bind: a token is required or startup refuses
target/release/ferrisres serve --host 0.0.0.0 --port 8080 --api-key "$FERRISRES_API_KEY"
```

Endpoints: `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`,
`GET /health`. SSE streaming and CORS are supported, so any OpenAI-compatible client
works.

### Security defaults

- `serve`, `cluster controller` and `cluster node` **refuse to start** on a non-loopback
  bind with no token. Pass `--api-key` (server) or `--token` /
  `$FERRISRES_CLUSTER_TOKEN` (cluster).
- Loopback bind is allowed without a key; `--allow-insecure-bind` is for a trusted LAN only.
- The server does not terminate TLS. Put a TLS reverse proxy in front of it.
- The cluster sends a shared Bearer token but has **no TLS and no mTLS**. Run it over
  Tailscale/WireGuard or another trusted network. See [`docs/security.md`](docs/security.md).

## Train and distil

```bash
# Train
target/release/ferrisres train --epochs 3 --data training.txt

# Distil a standard transformer into the native Block AttnRes shape
target/release/ferrisres distill \
  --model-path ./model.safetensors --config 27b-mm \
  --steps 10000 --tokenizer ./tokenizer.json --data training_data.txt \
  --converge 0.001 --converge-patience 100 --checkpoint-every 100

# Resume from a checkpoint
target/release/ferrisres distill --model-path ./model.safetensors \
  --steps 1000 --resume distilled_model.bin.checkpoint.bin
```

The distillation path converts standard transformer teachers (Gemma 4, LLaMA, Mistral,
Phi, Qwen) into native Block AttnRes students. An early 10-step smoke run on a Gemma 4 27B
teacher is recorded in [`docs/distillation.md`](docs/distillation.md); it is a data point,
not a validated conversion.

## Design direction

The long-term shape is a **Multimodal City of Experts**: many input encoders (vision,
audio, text), many output heads (vision, speech, video, action, scientific, tactile), MoE
expert routing, and elastic compute that adapts to the device at runtime. Most of those
pieces exist somewhere in the tree, but they are individually verified at best - this
paragraph is direction, not a delivered guarantee. The per-component index is
[`docs/source-index.md`](docs/source-index.md).

## Documentation

| Guide | Description |
|---|---|
| [Quick Start](docs/quickstart.md) | Get running in 5 minutes |
| [Feature matrix](docs/feature-matrix.md) | Verified vs implemented-unverified vs blocked models |
| [Performance on this host](docs/performance-this-host.md) | Measured prefill/decode, host caveats, iGPU comparison |
| [Architecture](docs/architecture.md) | Block AttnRes deep dive |
| [Distillation](docs/distillation.md) | Standard transformer → Block AttnRes conversion |
| [Loop conversion](docs/loop-conversion.md) | Import a model into the native structure with looped depth |
| [Security](docs/security.md) | Bind guard, server auth, cluster trust boundary |
| [Vulkan GGUF](docs/vulkan-gguf.md) | Resident pipeline, quant kernels, conformance |
| [Prefix cache](docs/prefix-cache-gguf.md) / [tool prefix](docs/tool-prefix-cache.md) | KV reuse for prompts and tool lists |
| [MTP inference](docs/mtp-inference.md) | Native multi-token speculative decoding |
| [Inference cluster](docs/adr-inference-cluster.md) | Placement, probes, capabilities, limits |
| [Engine scorecard](docs/engine-scorecard.md) | KV backend measurements and classifications |
| [Roadmap](docs/roadmap.md) | Milestones, queued research, open risks |
| [API Reference](docs/api-reference.md) | Public API, stability tiers, CLI |
| [Deployment](docs/deployment.md) | systemd, Docker, NixOS, security |

## Project structure

```
src/
├── main.rs, lib.rs      # CLI and public API
├── autodiff/           # reverse-mode autodiff
├── compute/            # wgpu buffers, WGSL kernels, distributed primitives
├── device/             # DeviceProfile, capabilities, dispatch plan
├── inference/          # generators, KV backends, tools, speculative, WASM sandbox
├── model/              # CPU/GPU models, GGUF + safetensors loaders, heads
├── training/           # f32/ternary trainers, optimizers, checkpoints, distillation
├── tokenizer/, corpus/ # tokenization and corpus preparation
├── security/           # Armor L0-L3
├── server/, cluster/   # OpenAI-compatible server and phase-1 cluster
├── multi_gpu/          # process-per-GPU local SGD
├── eval/, synthetic/   # evaluation and synthetic data
├── overlay/            # weight overlays
└── tensor/             # GPU tensor type
```

## Roadmap

The current roadmap is [`docs/roadmap.md`](docs/roadmap.md) for milestones and queued
research, with [`ROADMAP.md`](ROADMAP.md) for technical detail. The 27-phase table that
used to live in this file is gone: later work had made several of its "Done" and
"Planned" rows contradict the current docs.

## Contributing

The project is not yet open for external contributions while core development is ongoing.
Watch this repository for updates.

## License

FerrisRes is free and open-source software under the **GNU Affero General Public License
v3.0 or later** (AGPL-3.0-or-later). There is no commercial edition and no separate
commercial licence. See [`LICENSE`](LICENSE) for the full terms.

The model weights are a separate artefact under **Apache-2.0**, with a NOTICE naming the
teachers and corpora. Running the model requires no licence key, entitlement or network
call.
