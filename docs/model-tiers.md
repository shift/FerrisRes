# FerrisRes model tiers

Four sizes, all Block AttnRes with a looped middle, top-1 MoE, one KV head
(MQA), 3-bit KV, ternary experts and an NF4 head. The numbers are **calculated
from the layout** at 6.3 GB/s, ~40 GFLOP/s effective, 8k context — not
measured. The one measured run on a loaded machine was 2.5× below the bus
ceiling, so treat the tok/s column as a design constraint until `benchmark`
runs on a quiet host.

| tier | hidden | stored / visits | experts | vocab | params | disk | tok/s (i5, 8k) | KV @32k | train 2B tok |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Nano** | 512 | 6 / 7 | 2 | 32k | 46M | 17 MB | ~420 | 0.9 MB | 8 h |
| **Small** | 768 | 8 / 10 | 2 | 32k | 111M | 36 MB | ~163 | 2.7 MB | 18 h |
| **Base** | 1024 | 12 / 16 | 4 | 151k | 598M | 195 MB | ~49 | 5.4 MB | 100 h |
| **Large** | 1024 | 12 / 16 | 8 | 151k | 1013M | 299 MB | ~49 | 5.4 MB | 169 h |

Training hours in the table assume 2 B tokens, **one model visit**, dense GEMM
only, and **20 TFLOP/s effective**. That is ~31 % of the T4's FP16 tensor peak
(65 TFLOP/s), not its FP32 peak (8.1 TFLOP/s). The engine's current training path
is f32 and does not use tensor cores, so these hours are a tensor-core target,
not a current measurement. INT8 (130 TOPS) and INT4 (260 TOPS) are inference
throughputs; there is no quantized-training path.

The production first run uses 111 M parameters, **2 visits**, and ~15 % attention
overhead: `6 × 111M × 2 × 1.15 ≈ 1.53 GFLOP/token`, so 2 B tokens is
`3.06 × 10^18 FLOP`. (The tier table's visit count is 10 for Small; if that is
the training setting, multiply all compute and times by five.)

| path | effective | 2 B tokens, 1 T4 | 2 B tokens, 2 T4 |
|---|---:|---:|---:|
| f32 measured, 355 tok/s | 0.54 TFLOP/s (6.7 % of 8.1) | 65 days | 33 days |
| f32 tuned, ~1,200 tok/s | 1.84 TFLOP/s (23 %) | 19 days | 9.7 days |
| f32 at 100 % peak | 8.1 TFLOP/s | 4.4 days | 2.2 days |
| FP16 tensor at 30 % | 19.5 TFLOP/s | 44 h | 22 h |
| FP16 tensor at 36 % | 23.4 TFLOP/s | 36 h | **18 h** |
| FP16 tensor at 50 % | 32.5 TFLOP/s | 26 h | 13 h |
| FP16 tensor at 100 % | 65 TFLOP/s | 13 h | 6.5 h |

So **18 h for Small requires ~47 TFLOP/s aggregate**: two T4s at ~36 % of FP16
tensor peak, or one T4 at ~72 %. It is **not reachable on f32 at any
efficiency**: two T4s at the full 16.2 TFLOP/s f32 peak still need ~52 h for the
same 2 B tokens. At one visit the requirement is ~24 TFLOP/s, still above the
16.2 TFLOP/s two-card f32 peak; at ten visits it is ~236 TFLOP/s, beyond two
FP16 tensor cards.

Kaggle counts one quota hour per wall-clock hour even with both cards, so the
two-card rows are the quota-relevant ones. At the measured f32 rate that is
~33 days of wall clock for 2 B; at a tuned f32 9.7 days; at FP16 tensor 30 %
22 h. The original 30 h/week sentence (0.6, 3.3 and 5.6 weeks for Small, Base and
Large) holds only under the 20 TFLOP/s tensor-core assumption.

## Parameters against data

The token targets, the subject shares and the tokens-per-parameter per tier (and
the 1.56B-vs-2B gap) are in `corpus-distribution.md`.

## Tested hardware

What is verified and what is only designed is in `hardware-matrix.md`; a tier
claim without a measured row there is a design target. The per-host decode,
prefill and training expectations are in `performance-this-host.md`.

## Other points in the space

Ids and versions follow `naming.md`: `frs-n`, `frs-s`, `frs-b`, `frs-l`, with
variants and specialist roles as separate ids. The four tiers fix one shape. The alternatives — GQA instead of MQA, a code
tokenizer at 32k, hybrid sliding+global attention, bf16 on a T4, a larger MoE on
a unified-memory box — are in `hardware-shapes.md`, each changing one lever at a
time so a regression can be attributed.

## What each tier is for

- **Nano** — router, tool selector, Armor-class scanner, embeddings, and the
  draft model for speculative decoding. Not a chat model. Any tier can also
  carry a 768→256 embedding head (`embedding-head.md`); that is an adapter, not
  a second backbone.
- **Small** — the first shipping assistant: instant on a Telegram turn, 36 MB,
  fits a Pi 5.
- **Base** — quality tier for reasoning, longer answers and code.
- **Large** — capacity at the same decode speed, because top-1 reads one expert
  per visit. Worth it only if Base plateaus on quality and RAM allows.

## The three rules that set the sizes

1. **Vocabulary sets the head, and the head sets the floor.** At 151k vocab the
   head is 78 MB per token — 66% of Base's bytes at 8k and 26% of its
   parameters. At 111M it would be half the model, so Small and Nano use 32k.
2. **The loop core must fit L3.** Nano's one 512-wide layer (~1.5 MB) fits a
   Pi 5's 2 MB; Small's two 768-wide layers (~4.6 MB) fit the i5's 6 MB but not
   the Pi; Base's two 1024-wide layers (~5.9 MB) fit the i5 only. A core that
   does not fit re-reads RAM every pass.
3. **The tokenizer is the largest tensor.** A 151k head cannot fit a 111M
   model; the 32k design and its distillation consequences are in
   `tokenizer.md`. **Top-1 experts trade storage for capacity, not speed.** This is why Large
   exists at the same tok/s as Base, and why the family is defined by width and
   depth first, experts second.

## Context

Hybrid attention: sliding window 1024 with 1–4 global visits. KV with MQA and
3-bit is small (0.9–10.6 MB at 32k across the tiers), so context is limited by
**compute**, not memory: Base is ~36 tok/s at 32k and ~26 at 64k. The first
student trains at **8k** (soul + tools + retrieval + conversation at the p95);
32k needs a short YaRN extension phase, and 64k only a measured need. Claiming
32k without the extension would be a number the model cannot use.

## Target hardware (calculated)

Decode is memory-bound on both; the context penalty that dominates the i5
disappears at 256 GB/s.

| tier | MB/token | Strix Halo 256 GB/s | DGX Spark 273 GB/s |
|---|---:|---:|---:|
| Nano | 13.3 | ~9,600–13,500 tok/s | ~10,300–14,400 tok/s |
| Small | 27.1 | ~4,700–6,600 | ~5,000–7,100 |
| Base | 117.2 | ~1,100–1,500 | ~1,200–1,600 |
| Large | 117.3 | ~1,100–1,500 | ~1,200–1,600 |

Training 2B tokens at 50% of FP16 peak: Small ~12 h / 7 h, Base ~66 h / 40 h,
Large ~113 h / 68 h (Strix / Spark). With 128 GB unified, Base with Adam fits
without offload. These are roofline estimates; the engine's Vulkan path on
RDNA 3.5 and Blackwell is unverified and does not use tensor cores.

## What not to build

- 3B and above: ~2 tok/s at 6.3 GB/s, and 2B tokens of from-scratch training is
  20+ weeks of free quota.
- 7B/27B/75B: explicitly out.
- A 151k-vocab 111M: half the model would be a lookup table.

## Specialists

Armor L1 (~2.5M), a draft model (Nano), an embedding model, and a ranker/router.
Each is acquired by capability through the model runtime, each has its own card
and gate, and none is referenced by filename.
