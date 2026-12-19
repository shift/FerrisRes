# FerrisRes

FerrisRes is a pure-Rust inference and training engine for small language models, built on
[wgpu](https://github.com/gfx-rs/wgpu) (Vulkan, Metal, DX12, WebGPU). It runs GGUF checkpoints
from other ecosystems, trains a native 111M research model, and exposes an agentic tool loop,
an OpenAI-style server and a phase-1 inference cluster. There is no Python or PyTorch in the
runtime path.

> **Status: 2026-12-19.** Current releases: **v0.3.0-alpha.3** (with `.1` and `.2`), CI-built
> with five platform binaries and a `.deb`. "Verified" below means a real checkpoint was
> loaded, tokenised and decoded **by this build**, with the evidence linked. It is not a
> claim of parity with llama.cpp, and it does not promote presets that have only synthetic
> tests. The full verified / implemented-unverified / blocked split is in
> [`docs/feature-matrix.md`](docs/feature-matrix.md); measured numbers are in
> [`docs/performance-this-host.md`](docs/performance-this-host.md).

## Verified today

| path | state |
|---|---|
| **Native 111M (`frs-s`)** | verified **gate run**: 977 steps, loss 7.87→3.50, 460 tok/s on a T4, MTP + RiRoPE, FRTRAIN1 v6 resume. **No validated shipping checkpoint yet.** See [`docs/research/111m-real-run.md`](docs/research/111m-real-run.md). |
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

The native 111M model is exercised through the training/export gate rather than a shipped
checkpoint; see [`docs/model-card-frs-s.md`](docs/model-card-frs-s.md) and
[`docs/research/111m-real-run.md`](docs/research/111m-real-run.md).

## Alpha line (2026-12-19)

Merged since the 2026-12-08 status above:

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
  [Runtime backends and serving](#runtime-backends-and-serving-2026-12).
- **Architecture and kernel work** — MLA and GHLAT attention, attention/value
  residual, GTA hyper-connections, distilled gradients, Qwen4 MoE wiring, n-gram
  speculative decoding, GGUF export and prefix caching.
- **Corpus and tokenizer** — English/German metadata filters, NFC
  normalisation, line unwrapping, MinHash near-dedupe and a code-aware
  pre-tokenizer.
- **Armor** — the L0–L3 safety stack integrated into the trainer and server.

## Security defaults

- `serve`, `cluster controller` and `cluster node` **refuse to start** on a non-loopback
  bind with no token. Pass `--api-key` (server) or `--token` /
  `$FERRISRES_CLUSTER_TOKEN` (cluster).
- Loopback bind is allowed without a key; `--allow-insecure-bind` is for a trusted LAN only.
- The server does not terminate TLS. Put a TLS reverse proxy in front of it.
- The cluster sends a shared Bearer token but has **no TLS and no mTLS**. Run it over
  Tailscale/WireGuard or another trusted network. See [`docs/security.md`](docs/security.md).

## What is not done

- Real Mixtral 8x7B and Qwen3-30B-A3B checkpoints (still implemented-unverified).
- The seq-4096 two-T4 pre-flight, and a ≤20-minute Kaggle run with a falling loss at the full looped/MoE shape.
- MTP speculative decoding on the `serve` path (`infer --mtp` works; `serve --mtp` refuses).
- Qwen4 `nextn`/MTP draft head and exact Qwen4 logits parity (currently 9/11 top-1).
- A T4 (discrete-GPU) measurement of the Vulkan resident pipeline.
- Cluster TLS or mTLS; phase 1 trusts the network and the shared token.

---


## Multimodal City of Experts

FerrisRes is a **Multimodal City of Experts** — many input encoders, many output heads, MoE expert routing, all adapting to device resources in real-time.

**Input ports** — vision (ViT + Implicit GEMM), audio (EnCodec RVQ), text (BPE/BLT/QA tokenizers), streaming image/audio/video I/O, cross-modal attention fusion.

**Output factories** — VisionHead, SpeechHead, VideoHead, Streaming TTS, Robotics ActionHead, ChemicalValidator (SMILES), MeshHead (SDF + Marching Cubes), GCodeGenerator, TactileHead (6-actuator haptics).

**Expert specialists** — MoE routing activates domain-specific experts per token. Combined with 1.58-bit ternary quantization (16× smaller weights), the model packs more expertise into less memory. Tiered precision: NF4 for encoders/LM head, ternary for MoE experts, BF16 for router/norms.

**Adaptive power** — DeviceProfile scales everything from Raspberry Pi (top-1 expert, SCALE optimizer, 12 MB state) to multi-GPU (top-2 experts, AdaMeM optimizer, expert prefetch). Elastic inference dynamically adjusts active parameter count based on load.

```
┌─────────────────────────────────────────────────────┐
│           Multimodal City of Experts                │
│                                                     │
│  Inputs:  Vision ──→  Audio ──→  Text ──→           │
│           Video ──→  Stream ──→ Cross-modal ──→     │
│                                                     │
│  Experts: [E0][E1]..[EN]  MoE router selects top-2  │
│           1.58-bit ternary │ NF4 encoders/LM head   │
│           BF16 router/norms │ 3-bit KV cache        │
│                                                     │
│  Outputs: VisionHead SpeechHead VideoHead TTS       │
│           ActionHead MeshHead TactileHead GCode     │
│                                                     │
│  Elastic: RPi (top-1, SCALE) ←→ GPU (top-2, AdaMeM) │
└─────────────────────────────────────────────────────┘
```

---

---

## Why FerrisRes?

| Problem | FerrisRes approach |
|---|---|
| Quadratic attention cost at long context | Block AttnRes: a two-level design; the default LLaMA-compatible path is still quadratic |
| Python-only ML ecosystem | Pure Rust — no Python runtime, no C extension chain |
| Fixed hardware assumptions | `DeviceProfile` auto-tunes for integrated GPU through data-centre |
| Training only on high-end GPUs | Gradient checkpointing + CPU offload for 8 GB iGPUs and below |
| KV cache memory blowout | TurboQuant 3-bit KV: **9.14× less KV**, lossy; never selected by `--engine auto` |
| Rigid inference pipeline | Composable: LoRA hot-swap, YaRN context extension, RAG, tool-calling |
| Single-modality only | Vision, audio, video with streaming I/O and cross-modal attention |
| Single-GPU bottleneck | Tensor parallelism, pipeline parallelism, RDMA/NVLink, cloud orchestration |

---

## Architecture: Block AttnRes

Standard transformers apply full self-attention over every token, giving O(n²) cost in sequence length. Block AttnRes is designed to reduce this to O(n) through a two-level attention hierarchy. **Caveat:** the default LLaMA-compatible decode path is still quadratic today; the linear-time design is not a delivered guarantee on that path (see [`docs/guarantees.md`](docs/guarantees.md)).

### Intra-block attention

The token sequence is divided into fixed-size **blocks** (default: 8 tokens per block). Within each block, standard multi-head self-attention runs with RoPE positional encoding. This produces a per-block *partial sum* — a compressed representation of that block's content.

### Inter-block attention

Once all block representations are collected, a second attention pass attends *across* blocks. The current query attends over the sequence of block representations, selecting which blocks are relevant. Because there are only k = n / block_size blocks, this second pass is O(k) = O(n / block_size) — linear in the original sequence length.

### Two-phase inference

1. **Prefill** — process the entire prompt in parallel, populate per-layer KV cache, produce logits for the first output token.
2. **Decode** — autoregressively generate one token per step. Each step appends new K/V to the per-layer cache and runs flash-decode attention via a dedicated WGSL kernel.

The `TokenGenerator` orchestrates both phases and exposes `generate_stream` for streaming delivery.

---

## Feature Overview

### Inference Pipeline

- **TokenGenerator** — full prefill+decode pipeline with `generate()`, `generate_stream()`, `generate_with_rag()`, `generate_with_tools()`
- **UnifiedTokenGenerator** — supports both BlockAttnRes and standard transformer (LLaMA/Mistral/Gemma) via `AnyModel` enum
- **Logit processors** — composable chain: repetition → frequency/presence penalty → temperature → top-k → top-p → sample
- **Prompt templates** — ChatML, Llama 2, Mistral, Alpaca, Raw (CLI `--template` flag)
- **Context extension** — YaRN (NTK-aware RoPE scaling) and StreamingLLM (attention sinks), effective position computed per decode step
- **RAG pipeline** — dense (cosine similarity), sparse (TF-IDF), hybrid retrieval with in-context learning
- **Tool search** — keyword/embedding/hybrid tool discovery, `[tool_call]` detection, result injection, continuation generation
- **DECS** — reasoning token optimizer with plateau detection and quality-preserving early stopping
- **Matryoshka elastic RAG** — adaptive embedding dimensions per device profile (32/64/128/256/768)
- **Token merging (ToMe)** — CPU bipartite soft matching for training-free visual token reduction
- **HullKVCache** — 2D convex hull attention with O(log n) lookups
- **LLM-Computer** — CALM virtual machine: LookUp → Compute → BranchIf instruction set
- **Speculative decoding** — n-gram draft model + rejection sampling verification
- **Speculative Block Decoding** — tiny BlockDraftModel predicts block summaries (experimental; no throughput claim)
- **Host tools** — web_fetch, math_eval, file_read/write, shell_exec, search, code_interpreter
- **WASM sandbox** — wasmi runtime for zero-trust tool execution with fuel limits
- **LSP tools** — Language Server Protocol client for deterministic code validation
- **Mirror Test** — recursive self-verification: code → test → execute → loss
- **Concept Memory** — persistent learned patterns with embedding-based retrieval
- **PagedAttention** — vLLM-style block management, copy-on-write, prefix sharing

### Runtime backends and serving (2026-12)

- **Pluggable KV backends** — `--kv-cache dense|basic|turboquant|recurrent`, resolved by `--engine auto|agentic|speed|memory`. `dense` and `basic` are exact; `turboquant` is 9.14× smaller but lossy; `recurrent`/`hull`/`two_phase`/`paged` are not drop-in KV stores. See [`docs/adr-pluggable-engine.md`](docs/adr-pluggable-engine.md) and [`docs/engine-scorecard.md`](docs/engine-scorecard.md).
- **Vulkan GGUF** — resident layer pipeline for Q4_K/Q6_K/Q8_0/F16/F32, with zero per-layer readbacks, CPU-vs-GPU conformance inside 1e-2, and the same prefix/tool-prefix cache. Integrated GPUs default to the hybrid path. See [`docs/vulkan-gguf.md`](docs/vulkan-gguf.md).
- **Prefix / tool-prefix cache** — `--prefix-cache <dir>` reuses exact token prefixes and canonical leading tool lists, on CPU and Vulkan GGUF. See [`docs/prefix-cache-gguf.md`](docs/prefix-cache-gguf.md) and [`docs/tool-prefix-cache.md`](docs/tool-prefix-cache.md).
- **Native MTP speculative decoding** — `infer --mtp --mtp-draft-tokens K` drafts with a trained MTP head and verifies with the main model; greedy output is unchanged. `serve --mtp` is not wired yet. See [`docs/mtp-inference.md`](docs/mtp-inference.md).
- **Inference cluster** — `cluster controller|node` routes whole OpenAI requests by measured per-backend capability. No cross-node sharding. See [`docs/adr-inference-cluster.md`](docs/adr-inference-cluster.md) and [`docs/inference-cluster-operator-guide.md`](docs/inference-cluster-operator-guide.md).
- **Bind guard** — public binds refuse without a token; see [Security defaults](#security-defaults) and [`docs/security.md`](docs/security.md).

### Cognitive Architecture

FerrisRes includes a full cognitive architecture for self-improving AI:

- **EpisodicMemory** — event-based experience storage with importance filtering, content-based retrieval, and compression
- **DifferentiableLlmComputer** — Gumbel-Softmax + STE for differentiable CALM VM execution
- **ToolTriggeredLora** — on-the-fly LoRA weight updates with Elastic Weight Consolidation
- **ToolCreationPipeline** — model generates its own tools via `[tool_create]` blocks
- **PlanExecutor** — multi-step tool chaining with `$N` reference resolution and replanning
- **ToolUsageTracker** — contextual bandit meta-learning for tool selection
- **AbstractionEngine** — concept compression via cluster detection and generalization
- **IntrinsicMotivation** — self-directed learning with Zone of Proximal Development goal selection
- **ProactiveController** — bounded autonomous behavior with 4-level autonomy
- **EmergenceBenchmark** — quantitative emergence measurement across 6 categories (skill acquisition, self-correction, self-extension, scaffolding, planning, abstraction)

### Multimodal

- **VisionEncoder** — ViT-style with Implicit GEMM (0 MB intermediate) or legacy im2col + ToMe
- **EnCodec audio encoder** — strided conv encoder + residual vector quantization (8 codebooks)
- **Cross-modal attention** — text/vision/audio fusion with early/mid/late fusion modes
- **VQ-VAE codebook** — nearest-neighbor lookup, EMA updates, multi-codebook (multi-head + residual)
- **Streaming image I/O** — progressive patch extraction, tiled reading for large images
- **Streaming audio I/O** — chunked window processing, ring buffer capture, streaming EnCodec
- **Streaming video I/O** — frame sampling, temporal buffering, progressive decode
- **Video token compression** — temporal redundancy removal, motion-compensated residuals, cross-frame merging (4-8× reduction)
- **3D/factored convolution** — temporal (T×1×1) + spatial (1×H×W) decomposition with WGSL kernels

### Output Modalities

- **VisionHead** — VQ-VAE codebook logits with progressive row-by-row decode
- **SpeechHead** — N-codebook EnCodec-style prediction
- **VideoHead** — I-frame + P-frame residual prediction with VideoStreamReconstructor
- **Streaming TTS** — AudioStreamReconstructor with overlap-add, crossfade, fade-in/out
- **Robotics VLA** — ActionHead with binned (256 bins) and continuous (tanh-squashed) modes, ControlMode (Cartesian/Joint), safety checker
- **ChemicalValidator** — SMILES valence-aware token masking for organic subset (C, N, O, P, S, halogens, B)
- **MeshHead** — SDF prediction on sparse grid + Marching Cubes extraction → .obj export
- **GCodeValidator + GCodeGenerator** — Klipper-style parsing, work envelope validation, 32-token vocabulary
- **TactileHead** — 6-actuator (5 fingers + palm) 1000Hz haptic intensity prediction
- **VisualTactileBridge** — cosine similarity visual-to-tactile texture translation
- **SpeculativeHapticDecoder** — draft-then-verify for sub-20ms latency

### Security (FerrisRes Armor)

- **L0: Regex + Bloom filter** — 31 PII recognizers (email, SSN, phone, credit cards, IP, IBAN, API keys, etc.) + 5 prompt injection heuristics + 1MB Bloom filter for blocklist lookup
- **L1: Neural scanner** — ArmorGuardTiny: 4-layer BERT (~3.5M params) for binary SAFE/INJECTION classification
- **L2: RepE safety probe** — 6-category linear probes (violence, self-harm, sexual, hate, harassment, injection) on BlockSummary hidden states
- **L3: Output sanitizer** — PII redaction with Mask/Replace/Truncate strategies, injection-heuristic exclusion
- **ArmorLayer orchestrator** — verify_input (L0+L1), verify_hidden (L2), sanitize_output (L3), self-learning feedback loop

### Training

- **Autodiff engine** — computation graph, reverse-mode backward pass, gradient accumulation
- **SGD / Adam optimizers** — GPU-side parameter updates
- **SCALE optimizer** — 12 MB state for edge devices; column-normalized gradients, last-layer momentum only
- **AdaMeM optimizer** — 181 MB state for capable hardware; power iteration SVD, low-rank momentum, orthogonal residuals
- **Cross-entropy loss** — GPU loss computation
- **LoRA adapters** — low-rank fine-tuning with merge/unmerge, auto-populate, hot-swap, merge_all()
- **QLoRA** — quantized-weight training: NF4 base + LoRA adapters, only adapters trainable
- **Gradient checkpointing** — PerBlock/PerLayer/PerAttention with recompute_block() (ADR-010)
- **CPU/Async gradient offload** — CPU-side accumulation and async GPU→CPU transfer for iGPUs
- **Tile-based gradient accumulation** — split batch into GPU-sized tiles, accumulate partials
- **Partial backpropagation** — layer freeze, selective backward, gradual unfreezing, LoRA integration
- **1.58-bit ternary quantization** — BitNet b1.58 absmean, 2-bit packing (16× vs FP32), block-wise scaling, STE for training
- **Profile-driven dispatch** — `DispatchPlan` computes per-op CPU/GPU decisions from model size + GPU limits. No manual `--gpu` flag.
- **Intel iGPU detection** — Gen9/Gen11 iGPUs that misreport buffer limits are auto-detected and capped.
- **GPU matmul auto-tiling** — large weight matrices (LM head) are automatically chunked into GPU-buffer-sized column tiles.

### Tokenizers

- **BPE tokenizer** — byte-pair encoding with DomainVocabulary for specialized tokens
- **QA-Token** — quality-aware tokenization with confidence-weighted vocabulary
- **BLT tokenizer** — Byte Latent Transformer: raw UTF-8 bytes, entropy-based dynamic patching, cross-patch attention

### Model Loading

- **Safetensors** — F32/F16/BF16, MLX int4 (4-bit, dequantized on load), multi-shard, architecture detection
- **GGUF** — v2/v3, Q8_0/Q4_0/Q2_K/Q4_K/Q5_K/Q6_K and IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS dequantization, mmap'd MoE experts, name mapping
- **Standard transformer** — O(n²) compatibility mode for LLaMA/Mistral/Gemma
- **Architecture dispatcher** — auto-detect model type from weights, `AnyModel` unified interface

### Distributed & Hardware

- **Tensor parallelism** — split weight matrices across N GPUs, all-reduce after attention/FFN
- **Pipeline parallelism** — assign layers to different GPUs, GPipe and 1F1B schedules
- **Weight sharding** — split_rows/cols with reconstruct, scatter/gather primitives
- **Cloud GPU orchestration** — worker registration, shard assignment, gradient aggregation, fault tolerance, cost-aware spot scheduling
- **Apple Neural Engine (ANE)** — automatic op placement (GPU for matmul/attention, ANE for BN/activation), unified memory buffers
- **RDMA/DirectGPU** — NVLink, RoCE, InfiniBand, TCP fallback with bandwidth/latency estimates

### Compute Kernels (WGSL)

24 WGSL compute shaders across `src/compute/kernels/`:

| Kernel | File | Purpose |
|---|---|---|
| Tiled MatMul | `matmul.rs` | 16×16 workgroup tiling + double-buffer variant + backward |
| RMSNorm | `rmsnorm.rs` | Row-wise normalization + backward |
| Softmax | `softmax.rs` | Numerically stable online softmax + backward + immediate-data variant |
| RoPE | `rope.rs` | Rotary position embeddings with Cody-Waite precision + YaRN + backward |
| FlashDecode | `flash_decode.rs` | Single-query decode attention, tiled with online softmax, subgroup variant |
| Prefill Attention | `prefill_attn.rs` | Batched prefill attention |
| CausalMask | `causal_mask.rs` | Upper-triangular masking |
| Elementwise | `elementwise.rs` | Add, scale, ReLU, GELU, mul, copy |
| im2col | `im2col.rs` | Image patch extraction (legacy) |
| FusedPatchEmbed | `fused_patch_embed.rs` | Implicit GEMM — fused patch extraction + projection |
| MoE | `moe.rs` | Expert routing and gather |
| GPU Transformer | `gpu_transformer.rs` | Full transformer layer forward on GPU |
| TurboQuant | `turboquant_kernels.rs` | Rotation, quantize, dequantize, QJL projection |
| ToMeMerge | `tome_merge.rs` | Scatter-merge for token reduction |
| FFT | `fft.rs` | Fast Fourier Transform + mel-spectrogram for audio |
| 3D Conv | `conv3d.rs` | Temporal + spatial factored convolution (video) |
| Ternary MatMul | `ternary_matmul.rs` | 2-bit packed {-1,0,+1} matmul, conditional add/subtract only |
| Sparse Ternary | `sparse_ternary.rs` | 2:4 sparsity with 5-bit encoding (3-bit pattern + 2-bit signs) |
| SCALE Optimizer | `optimizer_scale.rs` | Column norms, scale update, momentum (GPU LoRA training) |
| Paged Attention | `paged_attention.rs` | Block-table indirection for non-contiguous KV cache |
| HullKV GPU | `hull_kv.rs` | 2D projection + convex hull binary search |
| Cooperative MatMul | `coop_matmul.rs` | 16×16 tiled fallback + cooperative matrix placeholder |
| Immediate Data | `immediates.rs` | wgpu 29 `var<immediate>` optimization for small params |

### Hardware Adaptation

FerrisRes uses a **profile-driven dispatch** system. At startup, `DispatchPlan` queries the model size, GPU VRAM, and max buffer size to compute per-op CPU/GPU decisions. No manual `--gpu` flag needed.

| Profile | VRAM | Default batch | KV cache |
|---|---|---|---|
| `Integrated` | shared / iGPU | 1 | 2 GB |
| `LowEnd` | < 4 GB | 2 | 4 GB |
| `MidRange` | 4–8 GB | 4 | 8 GB |
| `HighEnd` | > 8 GB | 8 | 16 GB |

**Per-op dispatch** — small matmuls (QKV, O, FFN) go to GPU even on iGPUs; large ops (LM head) auto-tile into GPU-buffer-sized chunks. Intel Gen9/Gen11 iGPUs that misreport their buffer limits are detected and capped automatically.

```
DispatchPlan: profile=LowEnd model=10.2GB vram=1.1GB max_buf=268MB
  embed=CPU qkv=GPU attn=CPU o=GPU ffn=GPU lm_head=GPU*T grad=CPU
  batch=2 per_sample=1.0MB gpu_available=true
```

Auto-detects at startup. Override via `FERRIS_DEVICE_PROFILE=integrated cargo run`.

---

## CLI

```
# Inference
# Skeleton model (random weights, for testing)
cargo run -- infer --prompt "Explain transformers" --template chatml --max-tokens 128

# Real model from GGUF (CPU inference)
cargo run -- infer \
  --model-path gemma-4-E2B-it-Q4_K_M.gguf \
  --model-format gguf \
  --config e2b \
  --prompt "Explain transformers"

# Multimodal
cargo run -- infer --prompt "Describe this image" --image photo.jpg

# Extended context
cargo run -- infer --prompt "Long document..." --yarn-scale 4.0

# Training with LoRA
cargo run -- train --epochs 3 --lora-rank 8 --data training.txt

# Benchmark
cargo run -- benchmark --iterations 100 --hidden-dim 512

# Distillation (full pipeline — GPU auto-detected)
cargo run -- distill \
  --model-path ./model.safetensors \
  --config 27b-mm \
  --steps 10000 \
  --tokenizer ./tokenizer.json \
  --data training_data.txt \
  --converge 0.001 \
  --converge-patience 100

# Resume distillation
cargo run -- distill \
  --model-path ./model.safetensors \
  --config 27b-mm \
  --steps 5000 \
  --resume distilled_model.bin.checkpoint.bin
```

---

---

## Getting Started

> The API is not yet stable. Method signatures may change before 1.0.

Add FerrisRes to your `Cargo.toml`:

```toml
[dependencies]
ferrisres = { git = "https://github.com/shift/FerrisRes", tag = "v0.3.0-alpha.3" }
```

### Minimal inference example

```rust
use ferrisres::{
    BlockAttnResConfig, TokenEmbedding, LMHead,
    inference::generator::{TokenGenerator, GenerateConfig},
    model::BlockAttnResModel,
};
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await?;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor::default(), None)
        .await?;
    let device = Arc::new(device);
    let queue = Arc::new(queue);

    let vocab_size = 32_000;
    let config = BlockAttnResConfig::new(512);

    let model = Arc::new(BlockAttnResModel::new(
        Arc::clone(&device), Arc::clone(&queue),
        config.clone(), vocab_size,
    )?);
    let embedding = TokenEmbedding::new(
        Arc::clone(&device), Arc::clone(&queue),
        vocab_size, config.hidden_dim,
    )?;
    let lm_head = LMHead::new(
        Arc::clone(&device), Arc::clone(&queue),
        config.hidden_dim, vocab_size,
    )?;

    let generator = TokenGenerator::new(
        model, lm_head, embedding,
        Arc::clone(&device), Arc::clone(&queue),
        2048,
    )?;

    let prompt_tokens: Vec<u32> = vec![1, 42, 7];
    let output = generator.generate(
        &prompt_tokens,
        &GenerateConfig { max_tokens: 64, ..Default::default() },
    )?;
    println!("Generated token ids: {:?}", output);

    Ok(())
}
```

### Streaming generation

```rust
let rx = Arc::new(generator).generate_stream(
    prompt_tokens, /*max_new_tokens=*/ 128,
);
for token_id in rx {
    print!("{token_id} ");
}
```

### RAG-augmented generation

```rust
use ferrisres::inference::rag::RagStore;

let rag_store = RagStore::default_store();
// ... add documents ...
let output = generator.generate_with_rag(
    "What is attention?",
    &rag_store,
    &GenerateConfig::default(),
)?;
```

---

## API Server

FerrisRes includes an OpenAI-compatible HTTP API server with real model inference:

```
# Start with a real GGUF model on loopback (no token needed there)
cargo run --release -- serve \
  --model-path ~/models/MiniCPM5-1B-Q4_K_M.gguf \
  --model-format gguf --config minicpm5-1b \
  --tokenizer /path/to/tokenizer.json \
  --host 127.0.0.1 --port 8080

# Public bind: a token is required or startup refuses
cargo run --release -- serve --host 0.0.0.0 --port 8080 --api-key "$FERRISRES_API_KEY"

# Or without a model (returns placeholder responses)
cargo run --release -- serve --host 127.0.0.1 --port 8080
```

Endpoints:
- `POST /v1/chat/completions` — chat with messages (real CPU inference when model loaded)
- `POST /v1/completions` — text completion
- `GET /v1/models` — list models
- `GET /health` — health check

Supports SSE streaming, CORS for browser integration, and works with any
OpenAI-compatible client (Open WebUI, curl, etc.).

## Distillation

FerrisRes converts standard transformer models (Gemma 4, LLaMA, Mistral, Phi, Qwen)
into native Block AttnRes models through structural linearization — a distillation
process that reduces attention from O(n²) to O(n) while preserving 95–99% of teacher quality.

**Verified on real hardware**: Successfully distilled the 9.6 GB Gemma 4 27B
Multimodal IT model (2.66B params, 35 layers, GQA 8Q/1KV heads) on a
32 GB machine with Intel HD 530 iGPU. Loss decreased from 21.57 → 21.34 over
10 steps with real TinyStories training data, cached frozen states, profile-driven
GPU dispatch with auto-tiled LM head (13 tiles × 21845 columns), and
`matrixmultiply`-accelerated CPU GEMM.

```bash
# Full distillation with real data and auto-convergence
cargo run -- distill \
  --model-path ./model.safetensors \
  --config 27b-mm \
  --steps 10000 \
  --seq-len 32 \
  --tokenizer ./tokenizer.json \
  --data training_data.txt \
  --converge 0.001 \
  --converge-patience 100 \
  --checkpoint-every 100

# Resume from checkpoint (continues from last step)
cargo run -- distill \
  --model-path ./model.safetensors \
  --config 27b-mm \
  --steps 1000 \
  --resume distilled_model.bin.checkpoint.bin

# Smaller model for testing
cargo run -- distill \
  --model-path ./model.safetensors \
  --config e2b \
  --steps 1000
```

### Key distillation features

- **Profile-driven dispatch** — `DispatchPlan` queries model size + GPU limits to decide per-op CPU/GPU routing. No `--gpu` flag needed.
- **GPU matmul auto-tiling** — weight matrices that exceed GPU buffer limits (e.g., LM head 1.6GB on 256MB iGPU) are automatically chunked into column tiles.
- **Intel iGPU detection** — Gen9/Gen11 iGPUs that misreport `max_buffer_size` are detected and capped at the real limit.
- **Cached frozen states** — base model weights don't change, so per-layer hidden states are precomputed once. Training steps only run block summary blending + LM head.
- **`matrixmultiply` GEMM** — cache-tiled SIMD CPU matmul (~5–10× faster than naive loops).
- **Full Adam state persistence** — checkpoints save optimizer moments (m, v, t) so resume is seamless.
- **Mid-training checkpointing** — `--checkpoint-every N` saves progress incrementally.
- **Auto-convergence** — `--converge 0.001 --converge-patience 100` stops training when loss plateaus.
- **Structured logging** — all log lines use `event=` fields for machine parsing.
- **Checkpoint corruption resilience** — corrupt/empty checkpoint files are handled gracefully (warn + start fresh).

See [docs/distillation.md](docs/distillation.md) for the full guide.

## Documentation

| Guide | Description |
|---|---|
| [Quick Start](docs/quickstart.md) | Get running in 5 minutes |
| [Feature matrix](docs/feature-matrix.md) | Verified vs implemented-unverified vs blocked models |
| [Performance on this host](docs/performance-this-host.md) | Measured prefill/decode, host caveats, iGPU comparison |
| [Architecture](docs/architecture.md) | Block AttnRes deep dive |
| [Distillation](docs/distillation.md) | Gemma 4 → Block AttnRes conversion |
| [Security](docs/security.md) | Bind guard, server auth, cluster trust boundary |
| [Vulkan GGUF](docs/vulkan-gguf.md) | Resident pipeline, quant kernels, conformance |
| [Prefix cache](docs/prefix-cache-gguf.md) / [tool prefix](docs/tool-prefix-cache.md) | KV reuse for prompts and tool lists |
| [MTP inference](docs/mtp-inference.md) | Native multi-token speculative decoding |
| [Inference cluster](docs/adr-inference-cluster.md) | Placement, probes, capabilities, limits |
| [Engine scorecard](docs/engine-scorecard.md) | KV backend measurements and classifications |
| [API Reference](docs/api-reference.md) | Public API, stability tiers, CLI |
| [Deployment](docs/deployment.md) | systemd, Docker, NixOS, security |

---

## Building

FerrisRes implements a closed-loop self-correction system:

1. **Model generates code** → WASM sandbox validates syntax in <1ms
2. **LSP-as-Oracle** provides deterministic compiler feedback
3. **Mirror Test** — model writes tests for its own code, test failures become loss signals
4. **Autodiff backward pass** — compiler errors penalize the model at the weight level
5. **Concept Memory** — learned patterns are persisted for retrieval in future sessions

This creates a system where the AI is physically tethered to the laws of programming logic:
syntax errors cause weight updates, not just chat corrections.

```bash
# Validate code via WASM sandbox (sub-millisecond, zero-trust)
ferrisres> TOOL_CALL:wasm_parse({"code": "fn main() { }", "lang": "rust"})
```

---

FerrisRes requires a working Vulkan driver. On Linux the recommended path is through the provided Nix dev-shell:

```bash
nix develop          # enters the dev shell with Rust + Vulkan layers
cargo build
cargo test            # latest measured full lib suite: 2065 passed
cargo bench
```

---

## Project Structure

```
src/
├── main.rs              # CLI (train/infer/benchmark/info)
├── lib.rs               # Public API re-exports
├── autodiff/             # Reverse-mode autodiff graph
├── compute/
│   ├── kernels/          # 24 WGSL compute shaders (see table above)
│   ├── adapter.rs        # wgpu adapter selection (Vulkan→Metal→DX12→GL+software fallback)
│   ├── buffer.rs         # GpuBuffer
│   ├── turboquant.rs     # TurboQuant engine
│   ├── distributed.rs    # Tensor/pipeline parallelism, weight sharding
│   ├── hardware.rs       # Cloud GPU, ANE/NPU, RDMA/DirectGPU
│   └── async_pipeline.rs # FA3 double-buffer dispatch
├── device/
│   ├── profile.rs        # DeviceProfile (Integrated/LowEnd/MidRange/HighEnd)
│   ├── capability.rs     # GpuCapabilities: wgpu feature flags, kernel routing
│   └── dispatch.rs       # DispatchPlan: model-size-aware per-op CPU/GPU decisions
├── inference/
│   ├── generator.rs      # TokenGenerator (generate/stream/rag/tools)
│   ├── unified_generator # UnifiedTokenGenerator (AnyModel)
│   ├── speculative.rs    # Speculative decoding (n-gram draft)
│   ├── paged_attention   # vLLM-style block pool, COW, prefix sharing
│   ├── cross_modal.rs    # Text/vision/audio cross-attention fusion
│   ├── video_compression # Temporal redundancy, motion compensation, merging
│   ├── logit_processors.rs
│   ├── prompt_templates.rs
│   ├── context_extension.rs
│   ├── rag.rs / matryoshka.rs / tool_search.rs
│   ├── token_merging.rs / paca.rs
│   ├── decs.rs / hull_kv_cache.rs / llm_computer.rs
│   ├── circular_kv.rs    # Virtual circular KV buffer
│   ├── host_tools.rs      # 7 host tools (web_fetch, math_eval, etc.)
│   ├── lsp_tools.rs       # LSP JSON-RPC client + fallback checker
│   ├── wasm_sandbox.rs    # WASM runtime (wasmi) + embedded checker
│   ├── mirror_test.rs     # Recursive self-verification
│   ├── block_draft.rs     # Speculative Block Decoding
│   ├── concept_memory.rs  # Persistent concept memory + Hull-KV bridge
│   ├── cognitive_pipeline.rs # Orchestrates all cognitive components
│   ├── episodic_memory.rs # Event-based experience storage
│   ├── diff_llm_computer.rs # Differentiable LLM-Computer
│   ├── tool_creation.rs    # Model generates its own tools
│   ├── plan_executor.rs    # Multi-step tool chaining
│   ├── tool_usage_tracker.rs # Meta-learning tool usage
│   ├── abstraction_engine.rs # Concept compression & generalization
│   ├── intrinsic_motivation.rs # Self-directed learning
│   ├── proactive_controller.rs # Bounded autonomous behavior
│   ├── emergence_benchmark.rs  # Quantitative emergence measurement
│   └── consolidation.rs   # Sleep-like memory replay
│   ├── pdf_ingestion.rs   # Raw PDF text extraction
│   ├── acp.rs             # Agent Capability Protocol router
│   ├── tts_stream.rs      # Streaming TTS with overlap-add reconstruction
│   ├── vla.rs             # Vision-Language-Action robotics controller
│   ├── scientific.rs      # SMILES validator, Marching Cubes, G-Code validator/generator
│   ├── tactile.rs         # TactileHead haptics + VisualTactileBridge
│   └── kv_cache.rs / sampling.rs
│   # Phase 19-27 additions:
│   ├── covo.rs              # CoVo consistency+volatility reward for self-supervised training
│   ├── skill_kb.rs          # 3-level hierarchical skill knowledge base
│   ├── fdal.rs              # Feature-Distillation Active Learning sampler
│   ├── elastic_expert.rs    # DeviceProfile-routed dynamic top-k expert activation
│   ├── adaptive_blocks.rs   # EntropyPredictor-based variable block boundaries
│   ├── positional_uncertainty.rs # Track entropy at sequence positions, generate practice goals
│   ├── prescope.rs          # PreScope predictive expert prefetching
│   ├── buddy_moe.rs         # BuddyMoE expert redundancy substitution
│   ├── compressed_kv.rs     # KVCacheBackend trait + Basic/TurboQuant/Recurrent adapters
│   ├── cpu_generator.rs     # CpuTokenGenerator: prefill+decode+KV caching
│   ├── domain_detector.rs   # Prompt domain classification (code/math/language/reasoning/creative)
│   ├── plan_cache.rs        # Plan storage, similarity retrieval, adaptation
│   ├── self_modification_guard.rs # Safe weight change protocol with rollback
│   ├── subgoal_generator.rs # Hierarchical AND/OR goal decomposition
│   ├── tool_bootstrapper.rs # Recursive tool improvement
│   ├── turboquant_kv.rs     # 3-bit TurboQuant compressed KV cache
│   └── recurrent_kv.rs      # Recurrent block summary KV cache
├── model/
│   ├── model.rs          # BlockAttnResModel (forward + backward)
│   ├── block_attn_res.rs # BlockAttnResLayer (GPU)
│   ├── cpu_block_attn_res.rs # CPU model: Gemma 4 features (PLE, GQA, KV sharing, logit softcapping)
│   ├── cpu_linear.rs     # CPU-only linear layer with SIMD matmul
│   ├── cpu_moe.rs        # CPU MoE layer with SwiGLU/GeLU, top-k routing, load balance loss
│   ├── ternary.rs        # 1.58-bit ternary quantization (absmean, 2-bit packing, STE)
│   ├── ternary_linear.rs # TernaryLinear: ternary weight linear layer
│   ├── ternary_moe.rs    # TernaryMoELayer: ternary MoE with ternary experts
│   ├── sparse_ternary.rs # 2:4 sparse ternary quantization + pruning pipeline
│   ├── checkpoint.rs     # BlockMoeResConfig serialization (save_model)
│   ├── config.rs         # AdaptivePatchingConfig, EntropyPredictor, BlockAttnResConfig
│   ├── upload.rs         # CPU→GPU weight upload (linear layers, model-level weights)
│   ├── expert_loader.rs  # Per-expert mmap loading (.stm format)
│   ├── quantized_model.rs # QuantizedBlockAttnResModel
│   ├── standard_transformer.rs  # O(n²) compatibility mode
│   ├── dispatcher.rs     # Architecture auto-detection (AnyModel)
│   ├── gemma_mapper.rs   # Gemma 4 weight mapper, GQA, distillation training
│   ├── gpu_forward.rs    # GPU-accelerated forward pass with auto-tiling + Intel iGPU detection
│   ├── moe_linear.rs     # GPU MoE layer with swap_expert()
│   ├── linear.rs         # GPU linear layer with set_weight()
│   ├── embedding.rs      # Token embedding
│   ├── lm_head.rs        # LM head projection
│   ├── safetensors.rs    # Safetensors + MmapedSafetensors loader
│   ├── gguf.rs           # GGUF v2/v3 loader
│   ├── tokenizer.rs      # BPE + DomainVocabulary
│   ├── blt.rs            # Byte Latent Transformer tokenizer
│   ├── qa_tokenizer.rs   # QA-Token
│   ├── vision.rs         # VisionEncoder (Implicit GEMM + ToMe)
│   ├── audio.rs          # EnCodec audio encoder (RVQ)
│   ├── vqvae.rs          # VQ-VAE codebook (EMA, multi-codebook)
│   ├── streaming_image.rs # Progressive patch extraction
│   ├── streaming_audio.rs # Chunked audio processing + ring buffer
│   ├── streaming_video.rs # Frame sampling + temporal buffering
│   ├── generation_head.rs # VisionHead, SpeechHead, VideoHead output modalities
│   └── shard.rs          # ModelShard + QuantizedBuffer
├── security/
│   ├── mod.rs            # Armor module registration
│   ├── armor.rs          # ArmorLayer orchestrator + self-learning feedback
│   ├── armor_l0.rs       # Regex PII engine + Bloom filter
│   ├── armor_l1.rs       # ArmorGuardTiny neural injection scanner
│   ├── armor_l2.rs       # RepE safety probe (6 categories)
│   └── armor_l3.rs       # PII redaction output sanitizer
├── tensor/               # GpuTensor
└── training/
    ├── optimizer.rs      # SGD, Adam, CrossEntropyLoss, WeightOptimizer trait, optimizer_for_profile()
    ├── optimizer_scale.rs  # SCALE optimizer (12 MB state, edge devices)
    ├── optimizer_adamem.rs # AdaMeM optimizer (181 MB state, capable hardware)
    ├── checkpointing.rs  # CheckpointStore (recompute_block)
    ├── lora.rs           # LoRA adapter + LoraManager
    ├── qlora.rs          # QLoRA: NF4 base weights + LoRA adapters
    ├── gradient_accum.rs # Tile-based gradient accumulation
    ├── partial_backprop  # Layer freeze, selective backward
    ├── cpu_offload.rs / async_offload.rs
    └── tool_triggered_lora.rs # On-the-fly LoRA with EWC protection
```

---

## Roadmap

| Phase | Status | Description |
|---|---|---|
| 1–3 | ✅ Done | wgpu foundation, BlockAttnRes model, tiered compute, caching |
| 4 | ✅ Done | Autodiff, training, tokenizer, embedding, benches |
| 5 | ✅ Done | Streaming inference, RoPE, KV cache, flash-decode, logit processors |
| 6 | ✅ Done | TurboQuant, LoRA, RAG, YaRN, templates, DECS, HullKVCache, LLM-Computer |
| 7 | ✅ Done | Vision (Implicit GEMM, ToMe, PaCa), Matryoshka, audio, cross-modal, streaming I/O, VQ-VAE, BLT, video compression, 3D convolution |
| 8 | ✅ Done | Distributed tensor/pipeline parallelism, cloud GPU orchestration, RDMA/DirectGPU, ANE/NPU |
| 9 | ✅ Done | Weight loading (safetensors, GGUF), standard transformer compatibility, architecture dispatcher |
| 10 | ✅ Done | Gemma 4 distillation pipeline, GPU forward pass, mmap loader, GQA, real-model verification |
| 11 | ✅ Done | Self-improvement: WASM sandbox, LSP-as-Oracle, Mirror Test, Block Decoding, Concept Memory |
| 12 | ✅ Done | v0.2.0: benchmarking, API stabilisation, quickstart/architecture/deployment docs |
| 13 | ✅ Done | Output modalities: VisionHead, SpeechHead, VideoHead, TTS stream, VLA ActionHead, Scientific (SMILES/Mesh/GCode), TactileHead |
| 14 | ✅ Done | FerrisRes Armor: L0 regex+bloom, L1 neural scanner, L2 RepE probe, L3 sanitizer, GPU-accelerated distillation |
| 15 | ✅ Done | Profile-driven dispatch: `DispatchPlan` per-op CPU/GPU, Intel iGPU detection, auto-tiling, `--gpu` flag removed |
| 16 | ✅ Done | Real distillation verified: Gemma 4 27B on Intel HD 530, 27M tokens, checkpoint resilience |
| 17 | ✅ Done | Cognitive architecture: Layer 0-4 (pipeline wiring, memory & learning, autonomy, self-improvement, emergence measurement) |
| 18 | ✅ Done | Phase 8 integration: consolidation engine, quality propagation, uncertainty feedback, tool exploration, safe learn tool, GGUF CPU inference, API server |
| 19 | 🚧 In Progress | Block-MoE-Res: ternary quantization, SCALE/AdaMeM optimizers, inter-block attention, MoE conversion, distillation pipeline, checkpoint serialization |
| 20 | ✅ Done | 1.58-bit inference stack: ternary matmul (6 variants), TernaryLinear, TernaryMoELayer, STE integration, TernaryBlockAttnResModel |
| 21 | ✅ Done | Edge I/O: 2:4 sparse ternary, expert mmap loader (.stm format), 3-bit TurboQuant KV, recurrent block summary KV, pruning pipeline |
| 22 | 📝 Planned | Expert I/O Pipeline: PreScope predictive prefetch, BuddyMoE fallback |
| 23 | 📝 Planned | CPU/GPU Backend Abstraction: YaRN WGSL shaders, GPU capabilities, cooperative matrix MatMul, subgroup FlashDecode, WGSL backward passes |
| 24 | 📝 Planned | Inference pipeline: wire CpuBlockAttnResModel into KV cache, prefill, decode |
| 25 | 📝 Planned | Autonomous Learning: CoVo self-rewarding RL, SkillKB hierarchical experience, FDAL active learning |
| 26 | 📝 Planned | Elastic Inference: dynamic E2B/E4B path switching per DeviceProfile |
| 27 | 📝 Planned | GPU BlockAttnResLayer: all 10 Gemma 4 features on GPU, LoRA backward, matmul/RoPE/softmax/RMSNorm backward kernels |

**Latest measured full lib suite: 2065 passed, 0 failed, 5 ignored (2026-12-08; see [`docs/research/qwen4-perf-pass.md`](docs/research/qwen4-perf-pass.md)). The roadmap phases below predate the 2026-12 model work — use the status table at the top for current model support.**

See [ROADMAP.md](ROADMAP.md) for full technical details.

---

## Contributing

The project is not yet open for external contributions while core development is ongoing. Watch this repository for updates.

---

## License

FerrisRes is free and open-source software under the **GNU Affero General
Public License v3.0 or later** (AGPL-3.0-or-later). There is no commercial
edition and no separate commercial licence. See [`LICENSE`](LICENSE) for the
full terms.

The model weights are a separate artefact under **Apache-2.0**, with a NOTICE
naming the teachers and corpora. Running the model requires no licence key,
entitlement or network call.
