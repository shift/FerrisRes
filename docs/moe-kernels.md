# MoE kernel options

Status: **opt-in and wired end-to-end; GPU tests run when a wgpu adapter is
available.** Existing models keep the historical f32 expert path and top-k
routing because every option below defaults to off.

## Enabling

On `BlockAttnResConfig` (GPU layers / model):

```rust
let mut cfg = BlockAttnResConfig::new(hidden_dim);
cfg.use_moe = true;
cfg.use_packed_moe_experts = true;      // packed 2-bit experts
cfg.moe_skip_expert = true;            // optional zero-output skip class
cfg.moe_skip_bias = -4.0;
cfg.use_eda_router = true;             // optional three-layer router MLP
cfg.eda_router_hidden = 64;
cfg.eda_router_state_dim = 16;
cfg.router_states_scale = 0.5;
```

`BlockAttnResLayer::new` forwards these flags to `MoELinearOptions`.
`BlockAttnResModel::forward` shares one zeroed EDA router-state buffer across
all MoE layers for the pass, so layer `l` consumes layer `l-1`'s carried state.
A standalone `MoELinear` keeps its own state buffer (call
`reset_eda_state()` to clear it). Router weights can be installed with
`set_eda_router(EdaRouter)`, or mutated via `eda_router_mut()` followed by
`sync_eda_weights()`.

On native checkpoints, `BlockMoeResConfig` has the same opt-in fields with
`#[serde(default)]`; omitting them keeps old JSON deserializing unchanged.
`use_packed_moe_experts = true` makes `checkpoint::load_model` validate the
expert tensor set and build a `PackedMoEExperts` from the `.up`/`.down`
tensors (per-block absmean ternary, default block 256). Missing or ambiguous
expert tensors return `FerrisResError::CheckpointTensor` naming the tensor
instead of silently falling back to the unpacked path. `upload::try_upload_layer`
then uploads those experts into a packed GPU `MoELinear` (`upload_packed` /
`upload_packed_experts`); the f32 path uses `upload_f32_experts`.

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

In `MoELinear::forward` the EDA path is GPU-backed (`compute::EdaRouterOp`,
three shader passes: layer1 tanh, layer2 tanh + state write, layer3 logits).
Its output classes are `num_experts + skip` when `moe_skip_expert` is set, and
the existing GPU top-k/softmax consumes those logits so selected experts,
top-k weights, and the zero-output skip class behave the same for f32 and
packed experts. With `use_eda_router` false the historical `gate_proj` dispatch
is unchanged. The CPU model mirrors the same flags through its `CpuMoELayer`
(`packed_experts`, `skip_bias`, `eda_router`) for model-level tests.

## Tests

CPU-only reference tests run without a GPU:

```
nix develop --command cargo test --lib moe_
nix develop --command cargo test --lib eda_router
nix develop --command cargo test --lib ternary
```

The packed GPU parity test is `tests/kernel_tests.rs::
test_moe_packed_gather_matches_cpu_reference`; it skips if no adapter exists.
Wiring tests added with this work:

- `tests/kernel_tests.rs::test_moe_linear_eda_router_wiring_and_disable_parity`
  (EDA off byte-identical to dense gate, EDA on top-k/state/skip, f32 + packed)
- `tests/kernel_tests.rs::test_checkpoint_upload_moe_packed_and_f32`
  (checkpoint-to-GPU upload, packed vs f32 output parity)
- `tests/moe_wire.rs` (checkpoint round-trip with/without flag, old JSON
  deserialization, named missing/ambiguous tensor errors, synthetic 2-layer
  model comparing packed vs f32, skip on/off, EDA on/off)

## Remaining / still unproven

- **Model-level perplexity** on a real trained checkpoint: f32 vs packed
  experts, skip route on/off, dense vs EDA router. Synthetic logits parity is
  tested; quality impact is not.
- **Real-shape parity** on a real model's dimensions/expert counts (e.g.
  >32 route classes are outside the current GPU top-k shader's 32-entry limit)
  and GPU numeric parity across block sizes and expert counts.
- **EDA router checkpoint mapping**: the loader can build zero/configured EDA
  routers from config, but there is no published-checkpoint tensor-name mapping
  or trained EDA weights in exports yet; the router weights must be installed
  programmatically (`set_eda_router`). Its "not a compatibility claim" status
  is unchanged.
- The f32 trainer export path still writes unpacked config defaults; packed
  loading is an inference/load-time opt-in, not a trainer format change.
