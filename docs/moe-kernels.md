# MoE kernel options

Status: **opt-in, CPU-verified; GPU numeric parity test included but requires a
wgpu adapter.** Existing models keep the historical f32 expert path and
top-k routing because every option below defaults to off.

Config fields live on `BlockAttnResConfig` and are `serde(default)`, so old
checkpoints deserialize unchanged.

| field | default | effect |
|---|---|---|
| `use_packed_moe_experts` | `false` | store MoE experts as packed 2-bit ternary |
| `moe_skip_expert` | `false` | append one route class that outputs zero |
| `moe_skip_bias` | `0.0` | constant bias on the skip route logit |
| `use_eda_router` | `false` | use the three-layer router MLP |
| `eda_router_hidden` | `0` | EDA router hidden width |
| `eda_router_state_dim` | `0` | EDA carried-state width |
| `router_states_scale` | `1.0` | scale on the carried router state |

## 1. Packed 2-bit experts

`MoELinear::new_with_options(..., MoELinearOptions { format:
MoeExpertFormat::Packed2Bit, packed_block_size, .. })` or
`MoELinear::new_packed(...)`.

Host representation: `model::moe_packed::PackedMoEExperts`.

- Quantisation: block-wise absmean ternary (`quantize_ternary_blocked`,
  default block 256), same `{-1, 0, +1}` levels and same 2-bit encoding as the
  CPU ternary path (`pack_ternary`).
- Layout: `ceil(rows*cols/4)` packed bytes per expert projection, each expert
  padded to a whole number of bytes, followed by one f32 scale per weight block.
- GPU: `MOE_PACKED_GATHER_WGSL` (`MoePackedExpertOp`) reads only the selected
  expert's packed slice and decodes 2-bit codes inside the dot product. It does
  not unpack the tensor to a temporary f32 buffer.
- Upload: `MoELinear::upload_packed_experts(&up, &down)` or
  `upload_packed(&PackedMoEExperts)`.
- `swap_expert` re-quantises and writes the packed slice for the f32-format
  `[gate | up | down]` argument.

Memory for one weight: f32 is 4 B; packed is 0.25 B plus `4/block_size` B for
scales. At block 256 that is `0.265625 B/weight`, **~15.1×** smaller (the
packed data alone is exactly 16×). For Base's ~104 MB of experts this is
~6.9 MB. Packed f32 buffers are not allocated at all.

## 2. Skip expert / router bias

With `moe_skip_expert`, the gate projection emits `num_experts + 1` logits. The
extra class has index `num_experts` and contributes zero output. Top-1 can
therefore choose "no expert"; the layer then adds only the residual outside the
MoE block. `moe_skip_bias` initialises the gate bias for that class, and the
bias can later be learned/updated like any other gate bias. With the flag off,
route count, top-k selection and softmax are identical to before.

CPU reference and tests: `model::moe_routing::{MoeRoutingConfig, route}`.

## 3. EDA router (optional)

`model::eda_router::EdaRouter` is a three-layer MLP:

```
input = [hidden_dim | previous router state (state_dim)]
w1: [hidden_dim + state_dim, router_hidden]
w2: [router_hidden, router_hidden]
w3: [router_hidden, num_experts]
state_next = h2[..state_dim] * router_states_scale
```

Weights are stored as flat f32 vecs and can be populated with
`EdaRouter::from_parts`, leaving room to map an external ZAYA-style router
checkpoint later. This is **not** a compatibility claim. When
`use_eda_router` is false, `router_logits` is the current dense gate matmul.

## Tests

CPU-only reference tests run without a GPU:

```
nix develop --command cargo test --lib moe_
nix develop --command cargo test --lib eda_router
nix develop --command cargo test --lib ternary
```

The packed GPU parity test is `tests/kernel_tests.rs::
test_moe_packed_gather_matches_cpu_reference`; it skips if no adapter exists.

## Remaining

- GPU numeric parity on real adapter across block sizes and expert counts.
- Model-level perplexity ablation: f32 vs packed experts, skip route on/off,
  dense vs EDA router.
- Upload path from the checkpoint loader into `upload_packed_experts`.
- The EDA router is not wired into `MoELinear::forward` yet; only the
  config/shape/state machinery exists. This keeps the default forward path
  untouched.
