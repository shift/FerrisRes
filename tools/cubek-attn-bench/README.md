# CubeK attention benchmark

A standalone crate (its own `[workspace]`) that measures **CubeK's own
tensor-core attention routine** on the target GPU. It is deliberately not a
hand-written kernel: the previous hand-rolled f16 CMMA design reached only
1.109 TFLOP/s, and the question now is whether the framework's CMMA path can
beat it.

## What it calls

`cubek_attention::forward::launch::launch_ref` with

```rust
Strategy::BlackboxAccelerated(BlueprintStrategy::Inferred(
    BlackboxAcceleratedStrategy { num_planes, seq_q, seq_kv },
))
```

`BlackboxAcceleratedRoutine` composes `cubek-matmul`'s multi-level routines and
selects CMMA instructions from the device's advertised
`features.matmul.cmma` set (`find_instruction_size`). If the device has no
matching instruction, the launch returns `Unavailable` rather than silently
falling back.

The crate also prints the advertised CMMA instruction list, so a missing f16
instruction is visible before blaming the kernel.

## Shape

`b=1, h=16, seq=4096, d=48`, causal, f16 in, f16 out, f32 accumulate — the
FerrisRes training shape. CubeK's attention model is MHA, so both Q and KV use
16 heads. FerrisRes is MQA (1 KV head), which is less work; treat the MHA number
as an upper bound for this head layout.

## Run

```bash
# needs rustc >= 1.95 (cubecl 0.11.4)
cargo run --release --bin cubek_attn_bench
```

`Cargo.lock` is checked in and pins `llvm-sys 231.0.4`; the newer `231.0.6`
that cargo would resolve today does not compile `pliron-llvm 0.19.0`.

On Kaggle, `scripts/kaggle/cubek_attn_bench/` clones this branch and runs the
same binary; no Vulkan userspace is needed because `cubecl-cuda` talks to the
driver directly.

## Status of the backend

`cubek-attention 0.3.1` implements the **forward** pass. Its **backward** module
is scaffolded — kernel bodies are `todo!()`. A training backend therefore needs
the backward implemented (or a different source) even if the forward number is
good. This crate measures forward only; it does not claim a training backend.

## Other kernels found

- `cubek-matmul 0.3.1`: the multi-level matmul engine (Simple, Multi-Row,
  Double-Buffering, Ordered, …), the source of the CMMA selection.
- `rust_ai_core` (docs.rs) ships a CubeCL FlashAttention; `unsloth-rs` warns
  that kernel-only microbenchmarks that ignore D2H/H2D are not a product result.
