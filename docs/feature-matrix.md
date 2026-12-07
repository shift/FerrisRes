# FerrisRes feature matrix

Status legend:

- ✅ **validated** for this model family
- 🟡 **partial**: implemented but library-only, not wired to this path, or not exercised
- 🟠 **in progress**: on a feature branch / not finished
- ❌ **not available / not applicable**
- — n/a

Families:

- **Ferris native** — the 110.7M BlockAttnRes / looped / MoE / ternary model trained by FerrisRes (`FRTRAIN1` checkpoints).
- **MiniCPM5-1B** — external dense `llama`-architecture GGUF, text-only, 24 layers, GQA.
- **Qwen4-35B-A3B** — external `qwen4exp` hybrid (Mamba-2 SSM + full attention + QSA indexer), MoE 256 top-8, PLE n-gram, MTP `nextn`, multimodal.

## Headline

| family | readiness |
|---|---|
| Ferris native | Broadest feature coverage (training, ternary, looped depth, MTP/RiRoPE, distillation), but **no validated shipping checkpoint**; many modules are library-only. |
| MiniCPM5-1B | Strongest **inference** readiness: readable, 10.09 tok/s decode, KV-cached, Armor, stop, sampling. No training; advanced inference features mostly unwired. |
| Qwen4-35B-A3B | **Not runnable yet**: quant types and architecture primitives are landing; tokenizer/SSM/QSA/MoE forward incomplete. |

## 1. Model loading & formats

| feature | Ferris | MiniCPM5 | Qwen4 | notes |
|---|---|---|---|---|
| GGUF v2/v3 loading | ✅ | ✅ | 🟠 | Qwen4 header/tensors parse; forward incomplete |
| Safetensors loading | ✅ | 🟡 | 🟠 | MiniCPM5 GGUF is the validated path |
| Architecture detection / name maps | ✅ | ✅ | 🟠 | `qwen4exp` map in progress |
| GGUF quant types | — | ✅ Q8_0/Q4_0/Q4_K/Q5_K/Q6_K | 🟠 F32/BF16/Q4_0/Q4K/Q5K/Q6K/**IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS** | IQ types on `feat/iq2-xxs` / `feat/iq3-xxs` |
| Multi-shard GGUF | ❌ | ❌ | — | not implemented; the gw Qwen4 is single-file |
| FRTRAIN1 checkpoints / resume | ✅ | — | — | v6 persists MTP + RiRoPE |
| Tied embedding/head | ✅ | ❌ untied | ❌ untied | |
| Tokenizer | ✅ 32k 0.2.0 | ✅ HF 130k | 🟠 GGUF `gpt2` + `qwen4` pre-tokenizer | qwen4 pre-tokenizer pending |
| Disk-lazy n-gram/PLE | — | — | 🟠 | `qwen4_ple.rs` (mmap/pread, per-row) |

## 2. Inference core

| feature | Ferris | MiniCPM5 | Qwen4 | notes |
|---|---|---|---|---|
| CPU decode, KV-cached | ✅ | ✅ | ❌ | `generate_cpu`/`forward_cached` |
| GPU (wgpu) decode | 🟡 | ❌ | ❌ | Ferris GPU decode correct only at `visits=1` |
| Streaming generation | ✅ (library) | 🟡 (CLI prints whole text) | ❌ | server SSE is a single chunk today |
| Sampling (temp/top-p/top-k/penalties/seed) | ✅ | ✅ | ❌ | |
| Stop sequences | ✅ | ✅ | ❌ | CPU + GPU, per-request |
| Chat templates | 🟡 | 🟡 | ❌ | training has Gemma/Qwen/LFM/Agentic; GGUF infer path uses raw/role text |
| Prefix KV cache | 🟡 student path | 🟠 wiring | ❌ | `feat/prefix-cache` |
| Paged attention | 🟡 | ❌ | 🟠 (QSA intrinsic) | |
| Compressed / TurboQuant / Hull / recurrent / circular KV | 🟡 | ❌ | ❌ | modules exist |
| KV sharing / `local_window` | ✅/🟡 | ❌ | — | looped models only |
| Context extension (YaRN/StreamingLLM) | ✅ | ❌ | 🟠 (partial M-RoPE) | `--yarn-scale` reaches the GPU skeleton only |
| Looped depth (`--visits`) | ✅ | — | — | |
| Speculative decoding (n-gram/block) | 🟡 | ❌ | 🟠 (MTP `nextn`) | |
| Native MTP head | ✅ training / 🟡 infer | ❌ | 🟠 | Qwen4 has `nextn` tensors |
| RiRoPE reindexing | 🟡 | ❌ | 🟠 (partial M-RoPE) | training feature; inference wiring limited |
| Single-pass attention / subgroup kernels | ✅ training path | ❌ | ❌ | `feat/kernel-perf`; T4 A/B pending |
| Batched prefill | 🟡 | 🟡 | ❌ | |
| Concurrency | ❌ | ❌ | ❌ | server is sequential today |

## 3. Agentic, tools, cognitive

| feature | Ferris | MiniCPM5 | Qwen4 | notes |
|---|---|---|---|---|
| 33 agentic special tokens + `ChatTemplate::Agentic` | ✅ | 🟡 (training only) | 🟡 | runtime adoption via server rewrite |
| `<tool_call>` parse / `<tool_result>` | ✅ | 🟡 | 🟡 | unified parser on main |
| Tool registry / search | ✅ | 🟡 | 🟡 | not wired into GGUF infer |
| Host tools (web/math/file/shell/search/code) | ✅ | 🟡 | 🟡 | library |
| WASM sandbox / LSP / mirror test / plan executor / tool creation / usage tracker | ✅/🟡 | 🟡 | 🟡 | modules; not on served path |
| Vision tool (Cactus/Mirage FFI) | ✅ library (feature-gated) | 🟡 host tool | 🟡 | OCR `<quarantine>` wrapping |
| RAG (dense/sparse/hybrid/Matryoshka/PDF) | ✅ modules | ❌/🟡 | ❌ | no SQLite/CLI wiring |
| Concept memory / episodic / abstraction / intrinsic / proactive / emergence / consolidation | ✅/🟡 | ❌ | ❌ | modules |
| Cognitive pipeline | 🟡 | ❌ | ❌ | built in `cmd_infer` but not attached to the GGUF teacher path |
| OpenAI server | 🟡 demo / 🟠 rewrite | 🟡 | 🟡 | tool calls, HF decode, SSE pending |
| Armor L0–L3 | ✅ | ✅ (output sanitize) | 🟡 | |

## 4. Vision / multimodal

| feature | Ferris | MiniCPM5 | Qwen4 | notes |
|---|---|---|---|---|
| Vision encoder / cross-modal / audio / VLA / output heads | 🟡 modules | ❌ | 🟠 | not trained/served |
| Image input (`--image`) | 🟡 student/Gemma | ❌ | 🟠 (`mmproj` exists) | Qwen4 is image-text-to-text |
| PLE n-gram / HC / SSM / QSA | — | — | 🟠 | Qwen4 port |

## 5. Weight-space / LoRA / self-edit

| feature | Ferris | MiniCPM5 | Qwen4 | notes |
|---|---|---|---|---|
| LoRA merge/unmerge (library) | ✅ | 🟡 | ❌ | |
| LoRA training via CLI | ❌ (`--lora-rank` rejected) | ❌ | ❌ | |
| QLoRA | ✅ library | ❌ | ❌ | |
| Tool-triggered LoRA + EWC | ✅ library | ❌ | ❌ | |
| LoRA sidecar at infer | 🟡 student `--lora-path` | 🟠 `feat/trial-eval` | ❌ | |
| Mid-session trial (real A/B, reversible) | 🟠 | 🟠 | ❌ | guard `sandbox_trial` is simulated today |
| Self-modification guard / snapshots / rollback | 🟡 | 🟡 | ❌ | design + library |
| Adapter registry / atomic swap / shadow replay | ❌ design only | ❌ | ❌ | `docs/self-editing.md` |

## 6. Training

| feature | Ferris | MiniCPM5 | Qwen4 | notes |
|---|---|---|---|---|
| CPU f32 reference trainer | ✅ | — | — | |
| GPU wgpu trainer | ✅ | — | — | |
| MTP + RiRoPE on GPU | ✅ | — | — | fresh-run only; v6 resume |
| Ternary / BF16 / STE | ✅ | — | — | |
| SGD / Adam / SCALE / AdaMeM | ✅ | — | — | |
| Gradient checkpointing / offload / accumulation / partial backprop | ✅ | — | — | |
| Distillation (Gemma→BlockAttnRes, KD) | ✅ | — | 🟠 (Qwen4 teacher KD not implemented) | |
| Export | 🟡 f32; MTP export refused | — | — | |
| Checkpoint v6 / resume | ✅ | — | — | |
| Corpus builder / tokenizer train / validation | ✅ | — | 🟠 (Qwen4 tokenizer pending) | |

## 7. Serving, hardware, distributed

| feature | Ferris | MiniCPM5 | Qwen4 | notes |
|---|---|---|---|---|
| OpenAI-compatible server (chat/completions/models/health) | 🟡 | 🟡 | 🟡 | rewrite in flight |
| Tools/tool_calls/streaming/auth in server | 🟠 | 🟠 | 🟠 | |
| `/v1/embeddings` | ❌ | ❌ | ❌ | server rewrite P1 |
| Device profiles / dispatch / iGPU detection | ✅ | ❌ | ❌ | GPU skeleton only |
| Vulkan/Metal/DX12/WebGPU | ✅ | ❌ (CPU GGUF) | ❌ | |
| Multi-GPU / tensor / pipeline / RDMA / cloud / ANE | 🟡 modules | ❌ | ❌ | training-oriented |
| Benchmarking | ✅ | 🟡 CPU | ❌ | |
| Tracing / structured events | ✅ | ✅ | 🟡 | |

## 8. Kernels

| feature | Ferris | MiniCPM5 | Qwen4 | notes |
|---|---|---|---|---|
| 24 WGSL compute kernels (matmul/attention/RMSNorm/softmax/RoPE/MoE/ternary/TurboQuant/ToMe/FFT/conv3d/paged/Hull/…) | ✅ | ❌ | ❌ | |
| Fused quant GEMV (Q4_K/Q5_K/Q6_K/Q8_0, IQ2/IQ3) | — | ✅ Q4_K/Q6_K | 🟠 IQ2/IQ3 | Rust CPU kernels |
| Cooperative matrix / immediates / sparse ternary | 🟡 | ❌ | ❌ | |

---

**Bottom line:** Ferris native is the broadest platform but lacks a validated shipping checkpoint. MiniCPM5 is the only family that is genuinely usable for real inference today, and its advanced features are mostly wiring rather than new machinery. Qwen4 is the largest engineering effort and is not yet runnable.
