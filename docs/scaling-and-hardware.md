# Scaling: hardware, data, and what a larger FerrisRes would need

Two numbers decide every larger model, and they are unrelated: **memory per
device** and **tokens available**. This file records both, so a 35 B conversation
starts from arithmetic rather than ambition.

## Per-tier hardware

Optimizer state is f32 masters + Adam (`12 bytes/param`), which is the floor for
training regardless of how small the shipped artefact is.

| tier | optimizer + weights | smallest sane device | comfortable | 1 epoch of the 208 M corpus |
|---|---:|---|---|---:|
| 111 M | 1.2 GB | any 8 GB | 24 GB | **0.7 h** on 1×A100 |
| 700 M | 7.8 GB | 24 GB (4090/A10) | 40–80 GB | 4.4 h |
| 1.5 B | 16.8 GB | 40 GB | 80 GB | 9.5 h |
| 3 B | 33.5 GB | **80 GB** | 2×80 GB | 18.9 h |
| 7 B | 78 GB | 2×80 GB + ZeRO-3 | 8×80 GB | 44 h |

At ~110 TFLOPS effective (35 % MFU on an A100). Our measured rate on a T4 is
**34 tok/s**, roughly 250× below that, which is a kernel problem, not a device
problem — see the kernel work rather than buying hardware to compensate.

## Data is the binding constraint, not GPUs

Chinchilla-ish is 20 tokens per parameter:

| tier | tokens needed | we have (0.21 B) | shortfall |
|---|---:|---:|---:|
| 111 M | 2.2 B | 0.21 B | 10× |
| 700 M | 14 B | 0.21 B | **67×** |
| 3 B | 60 B | 0.21 B | **286×** |

A 3 B model trained on 208 M tokens is 3.5 % trained: the hardware would finish in
19 hours and the result would be an expensive 111 M model. **Above ~700 M the next
spend is corpus, not GPUs.**

## A 35 B-A3B is expressible at our hidden size

| config | total | active | ternary weights |
|---|---:|---:|---:|
| h=768, 24 layers, 256 experts, inter 2048, top-8 | **29.2 B** | 1.07 B | 5 GiB |
| same, top-15 | 29.2 B | 1.87 B | 5 GiB |
| h=2048, 30 layers, 256 experts, inter **512**, top-8 | 24.6 B | 1.18 B | 5 GiB |

Fine-grained experts are what makes this fit: each is ~4.7 M parameters at inter
2048. Ternary keeps the total at ~5 GiB instead of ~70 GB.

**But it cannot be grown from 111 M.** The base can seed at most the experts that
already exist (two). The other 254 start random, the router has never seen them,
and training them is a 20 B-token run: ~38 h on 8×A100 at 35 % MFU — rentable —
against a corpus that is 96× short.

## What "designed larger, trained smaller" can honestly buy

A per-tenant pilot: allocate the full expert bank, mask the router to an active
subset, grow by upcycling.

```
[model.moe]
num_experts_max = 256   # the designed shape
active_experts  = 2     # what is trained today
```

- router logits for inactive experts are `-inf`, so tokens cannot reach a random expert;
- growth copies an existing expert + noise, unmasks it, and warms the router;
- the checkpoint records **both** numbers plus the mask, so an artefact contains only what was trained;
- acceptance: base weights bit-identical after growth, loss continuous across it, and a run at `active=2, max=256` costs the same per step as today.

What this buys is **format stability and growth headroom**; what it does not buy is
quality. Capacity without tokens is an empty filing cabinet.

## Multi-GPU: what exists and what does not

| piece | state |
|---|---|
| `multi_gpu/` — process-per-GPU, local-SGD weight exchange over `/dev/shm` | implemented; **one host only**, no NCCL |
| `compute/distributed.rs` — tensor/pipeline parallel, all-reduce | written, **never called by training** |
| per-step gradient all-reduce | **absent** |
| bf16/fp8 training | **absent** — f32 on tensor-core hardware wastes it |
| ZeRO/FSDP | **absent** — 7 B and above do not fit regardless of GPU count |

A rented 8-GPU node would use one GPU today; this already happened on a Kaggle
T4×2, where the second adapter idled.

## The order that follows

1. **Kernel efficiency on one GPU** — every later step depends on effective TFLOPS
2. **One A100 80 GB**: 700 M on 208 M tokens, ~4.4 h per epoch, no distributed code
3. **Corpus past 1 B tokens** before 1.5 B+, or the 67× shortfall becomes 286×
4. **Then** one-node data parallel with NCCL, provable by a 2-rank parity test

## MoA, and what a small model can be in one

A 111 M model in a mixture of much larger models is a **proposer**, not an
aggregator: it adds cheap diversity and a local fallback. Synthesising five drafts
needs context and reasoning a 110 M model does not have. Anything claiming
otherwise is a claim about a different model.
