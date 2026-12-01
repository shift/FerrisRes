# Packed ternary training: forward and dA

The GPU trainer used a dense f32 SGEMM for weights that are already ternary.
This branch packs each quantised linear into 2-bit words plus group scales and
runs a packed kernel for the forward and for dA. dW is unchanged.

All measurements below are from the **local Intel HD 530 (Skylake GT2) Vulkan
adapter**. The Kaggle T4 quota is exhausted until 5 December; the T4 command at
the end is verification, not a claim. The local numbers are not a substitute.

## What is packed

| path | weight representation | kernel |
|---|---|---|
| forward | 2-bit words + group scales | `ternary_packed_nn` |
| dA (`dC · Wᵀ`) | same words/scales, transposed tile | `ternary_packed_nt_da` |
| dW (`xᵀ · dy`) | none (needs no weights) | unchanged `sgemm4_tn_dw` |

Only tensors that [`ternary::should_quantise_tensor`] already ternarises are
packed: `q`, `k`, `v`, `o`, `gate`, `up`, `down`, including every MoE expert.
The token embedding and the LM head are deliberately not ternarised by the
precision contract, so they stay f32 and keep their existing path. Packing the
tied head would change the values the checkpoint records, which this change is
not allowed to do.

The f32 *forward copies* of quantised tensors are removed, not duplicated: the
master is the graph parameter node (STE writes its gradient; Adam updates it)
and the matmul reads the packed words. The f32 masters still live on device for
Adam, and so do its first/second moments.

## Scale layout, and why it is flat

`TernaryTensor::quantise` flattens a tensor and gives every 64 consecutive
elements one abs-mean scale. The kernel keeps that exact layout:

```
scale(row, col) = scales[(row * cols + col) / group_size]
```

packed as `scales[ceil(rows * cols / group_size)]`. For a projection whose
stored `cols` is a multiple of the group size this is the requested per-row
group array `scales[row * groups_per_row + group]`; `group_size == cols`
degenerates to one scale per stored row.

It cannot be *only* per-row groups: the f32 trainer stores every linear as
`[in, out]`, and the KV projections are `[768, 48]` while a group is 64. Two
groups therefore cross stored rows in exactly the tensors the float path
already quantises that way. A per-row-group kernel would change their scales
and the model's numerics. The flat index reproduces the existing quantiser for
every shape and still has the per-row-group form where the dimensions allow it.

## Kernel

`TERNARY_PACKED_WGSL` in `src/compute/kernels/ternary_matmul.rs` is the
`Sgemm4Op` 64×64 tile with a different B-tile loader:

* a 16×16 workgroup computes a 64×64 output tile, 32 reduction rows per stage;
* the B tile is unpacked from `u32` words (16 codes each), the code is turned
  into `-1/0/+1`, and the group scale is folded in while the tile is staged;
* four adjacent columns share one word and always one group (`group_size` is a
  multiple of 16, `col0` a multiple of 4), so the word load and integer
  division happen once per `vec4`, not once per element;
* the inner loop is the same 4×4 register FMA sequence as the f32 kernel, so
  the accumulation order is identical.

`flags & 1` selects the transposed B tile for dA; `flags & 2` makes dA
accumulate into the activation gradient, as `dispatch_nt` already did. The old
per-row `dispatch` entry point and its tests are untouched.

## Packing and its parity

At each refresh the model re-packs every quantised master:

* **device**: `TernaryPackOp` (`src/compute/kernels/ternary_pack.rs`), two passes
  per tensor — one workgroup per flat group computes the scale with the same
  sequential ascending sum and round-half-away rule as the host, then one thread
  per word writes the 16 codes and counts zeros. The master never leaves VRAM.
* **host fallback**: read master, `TernaryTensor::quantise`, `PackedTernary`,
  upload words and scales; the transfer is counted in `RefreshStats`.

`packing_is_lossless_and_keeps_the_quantised_scales` (library test) checks six
shapes, including `768×48` (groups crossing rows) and a shape smaller than one
group: every unpacked value equals the quantised value and every scale is
identical. `device_pack_matches_the_host_pack_before_any_arithmetic` checks the
device packer against the host packer on all 20 quantised tensors of a real
model, bit for bit.

## Parity gate

`tests/packed_ternary_parity.rs`, same seed and shape, ternary group 64, one
model with the current f32-forward-copy path and one packed:

| quantity | result |
|---|---|
| logits | abs 0.0, rel 0.0 |
| gradients, attention q/k/v/o | rel 0.0, abs 0.0 |
| gradients, FFN and expert FFN | rel 0.0, abs 0.0 |
| gradients, embedding and head | rel 0.0, abs 0.0 |
| gradients, norms/routers/scalars | rel 0.0, abs 0.0 |

They are bit-identical, not merely under 1e-5: the packed kernel stages the
same `code * scale` f32 and uses the same reduction order as `Sgemm4Op`.
`gpu_train_parity` (3 tests) and `gpu_refresh_parity` still pass; the refresh
test now compares host packing against device packing through the packed
forward/backward over three steps.

## Memory

Documented Small shape (110,729,480 parameters; 80 quantised tensors):

| | bytes |
|---|---:|
| f32 forward copies replaced | 342,097,920 |
| packed 2-bit words | 21,381,120 |
| group scales | 5,345,280 |
| packed + scales | 26,726,400 |
| ratio packed / replaced | **0.078 (12.8× smaller, 92.2 % saved)** |

The f32 masters (342,097,920 B) and Adam's two moments remain on device. The
saving is the forward copies only; it is not a reduction in the trained
artefact.

## Measured cost (local adapter, seq 128)

Five measured steps after one warm-up, mean per step, refresh excluded (it is
run once, `--ternary-refresh-every` controls it in training):

| path | total ms | forward ms | backward ms |
|---|---:|---:|---:|
| f32 | 4296 | 1331 | 2279 |
| ternary, dense f32 forward | 4378 | 1495 | 2089 |
| ternary, packed | 3997 | 1284 | 2062 |

Packed is about 7 % faster for the whole step in this pairing (forward 3.5 %,
backward 9.5 %). At seq 512, two measured steps after one warm-up: packed
14,442 ms against f32 15,070 ms (4.2 %), forward 5,239 vs 5,337, backward 8,188
vs 8,585. The iGPU is shared and noisy; run-to-run spread on the total is
roughly ±5 %, so these are the direction and the order of magnitude, not a
tight regression gate.

Per-kernel, one profiled step at seq 128 (16 timestamped kernels):

| kernel | calls | ms | GFLOP/s |
|---|---:|---:|---:|
| `ternary_packed_nn` | 160 | 573.1 | **42.7** |
| `ternary_packed_nt_da` | 160 | 546.1 | **44.8** |
| `sgemm4_tn_dw` (unchanged) | 177 | 776.5 | 39.8 |
| `sgemm4_nt_head` (unchanged, not ternary) | 1 | 101.0 | 63.8 |

## The ceiling, stated

The packed kernel reaches 42.7 GFLOP/s forward and 44.8 GFLOP/s for dA against
the 55–64 GFLOP/s the 4×4 f32 kernel reaches on this adapter. It is **not
bandwidth-bound at these shapes**:

* the kernel still issues one FMA per code because the group scale is folded
  into the tile; it cannot become a pure add without moving the scale out of
  the inner loop, which would change the reduction;
* each staged B element costs a word load, a shift/mask, a code comparison and
  a scale selection. The `vec4` loader cuts that to one word load and one
  integer division per four elements, which raised the kernel from 41.0/42.4 to
  42.7/44.8 GFLOP/s, but the unpack is still extra instructions the f32 kernel
  does not have;
* the weight traffic is already tiny: the packed words for the whole model are
  21 MB and each 64-row sequence tile reuses them. At 0.57 s for 24.5 GFLOP the
  implied weight read rate is well under 1 GB/s. This iGPU's ~20 GB/s is not
  the limit, so saving weight bytes does not make the kernel faster here.

The packed path wins modestly because it removes the f32 forward copies and
some of their traffic; it cannot win on arithmetic rate for the same tile until
the unpack is cheaper (for example pre-decoding a tile of codes with a subgroup
coalesced load, or a layout where the scale is one per tile). A device where
the GEMM is bandwidth-bound — a T4 at a large batch, or a larger sequence where
the weights no longer fit — is where the 12.8× smaller representation should
show its value. The 5 December run measures that; it does not assume it.

## The 5 December T4 run

One command, both paths, three assets of output:

```bash
scripts/bench-gpu-packed-ternary.sh \
    --steps 10 --warmup 2 --seq 1024 \
    --json /kaggle/working/packed_ternary.json
```

It runs the f32 baseline and the packed ternary path on the documented Small
shape, prints per-phase wall times and the packed/f32 memory table, and writes
the JSON summary. Kernel attribution:

```bash
FERRISRES_KERNEL_PROFILE=1 scripts/bench-gpu-packed-ternary.sh \
    --steps 1 --warmup 0 --seq 1024
```

## Not changed

The optimizer, the STE contract, and the checkpoint format are untouched. The
packed buffers are derived state, rebuilt from the master at refresh; nothing
about them is written to a checkpoint.
