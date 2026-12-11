# Tiled, K/V-reuse attention in the WGSL backend — design and experiment plan

**Status**: design only. No code is changed by this document.
**Base tree**: `spike/cubek-attention-bench` at `72e03f3`, which is the tree that
contains `ATTENTION_FWD_SUBGROUP`, `ATTENTION_BWD_A_SUBGROUP` and the RiRoPE
`block_size` parameter. Current `main` (`19f3723`) contains the same subgroup
kernels and `block_size` parameter, so the design applies there as well; line
numbers below are against the base tree named here. (`d661d20` was an older,
divergent `perf/backward-sgemm` base and is not current `main`.)
**Target shape**: `seq 4096`, 16 query heads, 1 KV head expanded to 16, head_dim
48, f32, causal — `examples/gpu_train_bench.rs` (`num_layers: 8`, `visits: 2`,
`num_heads: 16`, `num_kv_heads: 1`, `head_dim: 48`), i.e. 16 attention
applications per training step.

**Evidence labels** used throughout:

| tag | meaning |
|---|---|
| **[M]** | measured, with the command or document named |
| **[D]** | derived arithmetic from a [M] input; reproducible from §8 |
| **[I]** | inference or hypothesis, not measured |

The profile this design starts from is supplied with the task: **forward
attention ≈ 4.6 s, `attention_bwd_a` ≈ 10.8 s, in a 27.4 s step** [M]. It is
consistent with two in-tree records: `docs/45h-campaign-status.md` records
`27,422.6 ms` and 149.4 tok/s for a single T4 at seq 4096 on `19f3723` [M], and
`docs/architecture/cubecl-backend-spike.md` names `attention_bwd_a ~10.8 s` as
the dominant term [M]. The per-call numbers below are derived from those totals
(4.6 s / 16 = 287.5 ms, 10.8 s / 16 = 675 ms per call) and must be confirmed by
the profile table in stage 0 before any kernel is written.

---

## 1. What the current kernel actually does

### 1.1 Dispatch

Both attention kernels are one workgroup per `(token, head)`:

```rust
// src/autodiff/gpu_ops.rs:2150 (attention_forward_block)
self.dispatch(&self.attention_fwd, enc, &[q, k, v, out], &p,
              elements, (seq, heads, 1))      // grid = (seq, heads, 1)
```

* Forward: `seq × heads = 4096 × 16 = 65,536` workgroups, 64 lanes each.
* Backward: the same grid, dispatched once per head chunk. At seq 4096
  `per_head = 4096² × 4 = 64 MiB`, so
  `head_chunk = 64 MiB / 64 MiB = 1`: **one head per dispatch**, 32 dispatches
  (16 × `bwd_a`, 16 × `bwd_b`) per attention application
  (`src/autodiff/backward.rs:1799-1802`).

Three facts follow from the grid shape:

1. The workgroup caches **Q** (and, in `bwd_a`, `dout`) in
   `var<workgroup> qs[256]`, and re-reads **K and V from global for every
   query row**. There is no query tiling, so K/V are fetched `seq/2` times.
2. The row maximum and normaliser are reduced over a *64-key tile at a time*
   with `subgroupMax`/`subgroupAdd` plus a workgroup array — six
   `workgroupBarrier()` per tile.
3. `bwd_a` **recomputes** the row statistics from scratch: the forward never
   writes a logsumexp, so `bwd_a` runs a full extra pass over K to recover the
   max and the denominator.

### 1.2 Traffic per application, and per step

With `N = 4096`, `H = 16`, `d = 48`, 4 bytes, causal pairs
`P = N(N+1)/2 = 8,390,656` [D]:

* one tensor, one head, one pass: `P × d × 4 = 1.611 GB`
* one tensor, all 16 heads: `25.78 GB`

| kernel | tensors read | issued global bytes, per application | per step (×16) |
|---|---|---:|---:|
| `attention_fwd` | K, V | 51.55 GB | **824.8 GB** |
| `attention_bwd_a` | K (score pass), V (dP), K (dQ pass) | 77.33 GB | 1,237 GB |
| `attention_bwd_b` | Q, dout, `probs`, `ds` | 52.6 GB | 842 GB |
| scratch `probs`+`ds` | write/write/read/read | 2.7 GB | 43 GB |

Two properties of these numbers matter more than their size:

**They are not DRAM traffic.** One head's K and V are 786 KB each; the grid is
`x = t, y = h`, so a wave of workgroups shares one head's KV and it stays in the
T4's 4 MB L2. The 824 GB is L2/`L1` and sector traffic, not 824 GB from HBM.

**The kernels are far below the machine's balance point.** Forward moves
51.55 GB to do 25.78 GFLOP: **0.5 FLOP/byte**. The T4's balance point at
8.1 TFLOP/s f32 and 320 GB/s is **25 FLOP/byte** [D]. The achieved rates implied
by the profile are 89.7 GFLOP/s forward and 57.3 GFLOP/s for `bwd_a`'s three
matmuls [D] — 1.1 % and 0.7 % of the f32 peak. A kernel at 0.5 FLOP/byte can
only run at ~160 GFLOP/s even if it hit DRAM bandwidth exactly, and the profile
implies ~180 GB/s of issued traffic. So **the current kernel is bound by issued
memory traffic and instruction issue, not by arithmetic** [I, consistent with
the measured rates].

One specific suspect in that traffic, which the experiment must settle rather
than assume [I]: in the score pass each lane owns one *key* and loops over `d`.
For a fixed `d`, 32 lanes touch 32 rows that are `heads × head_dim × 4 = 3072`
bytes apart, so a warp's 32 loads become 32 separate 32-byte sectors for 128
bytes of useful data (8× sector amplification) **unless** the L1 keeps each
sector across the 48 iterations of the `d` loop, which it should because the 48
loads are contiguous. The V pass has no such pattern: for a fixed key, the 48
active lanes read 192 contiguous bytes. So the amplification is bounded and
unknown; §5 turns it into a measurable question.

### 1.3 Barriers

Per 64-key tile, the subgroup forward issues six `workgroupBarrier()` calls:
two in `reduce_max`, two in `reduce_sum`, one after the probability store and
one after the V accumulation. Tiles per head
`Σ_t ceil((t+1)/64) = 133,120` [D], so:

| | count |
|---|---:|
| KV tile iterations per application | 2,129,920 |
| `workgroupBarrier()` per application | 12,779,520 |
| `workgroupBarrier()` per step | **204.5 M** |

The cost is not the barrier instruction itself but what it serialises: each
barrier sits between a 64-lane reduction and a load whose latency cannot be
hidden, because the next tile cannot start until the current one's weighted V
has been accumulated. `bwd_a` additionally ends with a `storageBarrier()`
between the `ds` write and the `dq` read of the same row.

The in-tree record for the same change on the local iGPU is the strongest
supporting evidence that this is structural and not a tuning problem:
`docs/gpu-kernel-efficiency.md` reports that moving from a seq-sized score row
to 64-key tiles with one lane per key took `attention_fwd` from 2707.5 ms to
110.9 ms and `attention_bwd_a` from 5295.2 ms to 152.1 ms at seq 128 (24.4× and
34.8×), and then states the remaining lever outright: *"each (t, head)
workgroup re-reads K and V for its row, so K/V traffic is `seq²·head_dim` per
head. Processing 4–8 query rows per workgroup (a flash-style Q tile) divides
that traffic by 4–8 and is the single largest remaining structural win."* [M]

This design is that change, plus the backward.

---

## 2. Tiled forward

### 2.1 Parameters

| parameter | value | why |
|---|---|---|
| `Br` (query rows per workgroup) | **16** | 16 lanes per row × 16 rows = 256 lanes; `Br=16` with `Bc=64` gives exactly one masked tile per query block (§2.5) |
| `Bc` (keys per tile) | **64** | 64 keys / 16 lanes = 4 scores per lane, integer; `Bc=32` halves shared memory for the small preset |
| workgroup | **256 lanes** (8 warps, 2 row groups per warp) | 8 independent row groups per workgroup; all reductions are intra-warp |
| grid | `(seq/Br, heads) = (256, 16) = 4,096` workgroups | 16× fewer than today |
| shared memory | **30.0 KB** | under 32 KB so a 48 KB device is comfortable (§2.3) |
| small preset | `Br=8, Bc=32`, **14.4 KB** | for a device that reports only 16 KB |

`Br` is the lever on traffic: K/V issued bytes fall by `Br` for the forward and
by roughly `min(Br,Bc)` for the backward. `Bc` is the lever on barrier count and
on the k-loop trip count. `Br=16` is deliberately conservative: the reference
implementation's `Bc=64` regression at `d=64` came from register pressure
raising occupancy cost, not from the tile itself [M,
`flash-attention-sm75` DESIGN.md §3.3], and WGSL has no register-count control,
so the first experiment should not stack a large tile on an unmeasured kernel.

### 2.2 Mapping `head_dim = 48` to lanes

48 is 1.5 warps, which is why the current kernel leaves lanes 48–63 idle in the
V pass. The tiled layout avoids that entirely by splitting on *keys*, not on
`d`:

```
workgroup: 256 lanes = 8 warps
  warp w owns row group w  -> query rows 2w, 2w+1        (Br = 16)
  lane l in warp w:  row = 2w + (l / 16),  half = l % 16
  half h owns keys       k0 + 4h + {0,1,2,3}              (Bc = 64, 4 keys per lane)
  half h owns output dims d = 3h + {0,1,2}                (d = 48, 3 dims per lane)
```

Properties:

* **No idle lanes.** 16 lanes × 4 keys = 64 keys; 16 lanes × 3 dims = 48 dims.
* **No workgroup reduction.** Each row's max, denominator and `Δ` reduce over
  the 16 lanes of one half-warp, with `subgroupShuffleXor(v, 1/2/4/8)`. If naga
  rejects `subgroupShuffleXor`, the fallback is `subgroupShuffle` with an
  explicit index `(lane & ~15) | ((lane + delta) & 15)`; both keep the whole
  reduction inside one warp, so it needs no barrier.
* **Q in registers.** Each lane holds its row's 48 Q values (48 `f32`
  registers). Duplicating Q 16× per row is the price of a complete 48-FMA dot
  with no cross-lane reduction per score, and it is paid once per kernel
  invocation, not per tile. Registers: 48 (Q) + 3 (O accumulator) + ~12 working
  ≈ 65 per lane, 256 lanes = 16.6 K registers per workgroup, 3–4 workgroups
  resident per SM on the T4's 64 K-register file [I].
* **Alternative** if register pressure hurts: stage the Q tile in shared memory
  (16 × 52 × 4 = 3.3 KB) and read it 48 times per dot. That trades 48 registers
  for one shared load per FMA, which is worse; keep it as the fallback only.

Vectors: nothing in the inner loop is `vec4` because 48 is not a multiple of 4
and the rows are padded. The padding rule (§2.3) is what makes scalar access
conflict-free-ish; `vec4` alignment would force `d = 48` to be read as 12
`vec4`s and only 12 of 32 lanes would be active. Scalar is correct here.

### 2.3 Shared memory, and why it fits

All sizes in bytes, `f32`, row stride padded to `52` words (`48 + 4`: a multiple
of 4 for future `vec4` alignment, but not a multiple of 32, so a column walk
does not hit one bank). `pad = 52`.

Forward, `Br=16, Bc=64`:

| buffer | shape | bytes | life |
|---|---|---:|---|
| `sK` | `Bc × pad` | 13,312 | staged → read by QKᵀ → **free** |
| `sV` | `Bc × pad` | 13,312 | staged → read by P·V |
| `sP` | `Br × Bc` | 4,096 | written after softmax → read by P·V |
| `red` | 8 | 32 | per-warp bookkeeping |
| **total** | | **30,752 = 30.0 KB** | |

Aliasing is available and is *not* used in the forward: `sP` could live in
`sK`'s 13.3 KB after QKᵀ, saving 4 KB, but it costs one extra barrier between
"last read of K" and "first write of P" and makes the buffer's two meanings
depend on a phase boundary. 30 KB is inside the 48 KB budget without it; take
the aliasing only if a 32 KB device must be supported with `Br=16`.

`Br=8, Bc=32` preset: `sK` 6,656 + `sV` 6,656 + `sP` 1,024 + `red` 32 = **14.4 KB**,
which fits wgpu's portable 16 KB default.

Per-tile sequence and barrier count:

```
stage K,V (coalesced: lane i loads flat element i)
workgroupBarrier()                      # 1
for each row group: 4 scores/lane, 192 FMA from registers x sK
  row max, exp, row sum  -> subgroup shuffles, no barrier
write sP (4 values per lane)
workgroupBarrier()                      # 2
for each row group: 3 output dims/lane, 64 FMA per dim from sP x sV
workgroupBarrier()                      # 3  (next tile overwrites K,V,P)
```

**Three barriers per tile instead of six**, and 16× fewer tiles.

### 2.4 Online softmax

Standard flash update, one pass, in tile order:

```
m_new = max(m_run, row_max(S_tile))
alpha = exp(m_run - m_new)
l_run = l_run * alpha + row_sum(exp(S_tile - m_new))
O     = O * alpha + (exp(S_tile - m_new) · V_tile)
m_run = m_new
```

At the end, `O /= l_run`, and the row's logsumexp
`lse = m_run + log(l_run)` is **written to a new `[heads, seq]` f32 buffer**.
That buffer is the single most valuable output of the forward rewrite: it
removes `bwd_a`'s entire first pass over K (§3.1). Size:
`16 × 4096 × 4 = 256 KB`.

### 2.5 Causal tile skip

With `Br=16`, `Bc=64`, a query block `[q0, q0+15]` covers at most one
64-key tile boundary, so per query block:

| case | condition | what runs |
|---|---|---|
| above diagonal | `k0 > q1` | loop `break`s; never entered |
| full below | `k1 <= q0` | no mask, no bounds check in the inner loop |
| partial | otherwise | per-element `key <= query` predicate; **exactly one tile per query block** |

The masked tiles are `256 per head of 8,320` tiles = **3.1 %** of the work, so
the predicate disappears from the inner loop for 97 % of tiles. This is the
real gain of tile-level masking: **branch uniformity**, not skipped work. The
reference reports 40–50 % fewer FLOPs from causal tile pruning [M,
`flash-attention-sm75` §2.5/§5.3], but its baseline computes the full `N²`
matrix. This kernel's per-row loop already stops at `t`, so the triangular
work is already skipped and the pruning saves only the within-block triangle
(≈ `Br·Bc/2` per block, 1.6 % here). Do not expect the reference's number.

`block_size > 0` (RiRoPE block-local) does **not** fit this scheme: with
`block_size = 8` a 16-row query block spans four disjoint key ranges, so the
"full below" fast path is invalid and every tile becomes a partial tile with a
per-row lower bound. Design decision: **the tiled kernel runs only when
`block_size == 0`**; `block_size > 0` keeps the current row kernel. The
production run uses `block_size = 0` [M: `src/training/gpu_trainer.rs:921-924`
maps `None` rirope to `(0, 0)`, and the 45 h campaign trains full attention].

### 2.6 Dispatch and selection

* New entry point next to `attention_forward_block`, same bindings plus
  `lse`. The *shader* is chosen at pipeline build time, as
  `ATTENTION_FWD_SUBGROUP` already is (`SUBGROUP` present **and**
  `device.limits().max_compute_workgroup_storage_size >= 32768`); the
  *dispatch* then chooses between the tiled and the current entry point on
  `block_size == 0` and (for the first experiment) `head_dim == 48`.
  Everything else keeps today's kernel, so a wrong tile never reaches a device
  that cannot run it.
* A `FERRISRES_ATTN_TILED=1` switch, independent of the shader choice, so one
  binary can A/B both paths in one session — the same pattern as
  `FERRISRES_SCALAR_FALLBACK` used by `scripts/kaggle/attention_ab/`
  `train_attention_ab.py`.
* `head_dim != 48` in the general case: `Bc` stays 64, the dims-per-lane becomes
  `ceil(d/16)` and the mask is `d < head_dim`; that is a later generalisation,
  not part of the first gate.

---

## 3. Backward

### 3.1 Statistics kept from the forward

| statistic | who writes | who reads | size |
|---|---|---|---|
| `lse[row] = m_run + log(l_run)` | forward | `bwd_a`, and `bwd_b` under strategies (B)/(C) of §3.4 | 256 KB |
| `Δ[row] = Σ_s P·dP` | computed inside the tile loop | same kernel | registers |

`lse` removes `bwd_a`'s first pass (max, then denominator) over K entirely.
Today that pass is 25.8 GB of issued K reads per application. Keeping `Δ`
in-kernel (rather than `rowsum(dO ∘ O)` from a separate buffer) avoids a
dependency on the forward's output buffer still being alive in the tape, and
avoids a 256 KB buffer and a launch [I: the tape's value-liveness rules were not
audited for this design].

**Numerical consequence**: `lse` is reduced in tile order by
`subgroupAdd`, so `P` computed in the backward is not bit-identical to `P`
written by today's `bwd_a`, which reduces in its own order. The current
forward/backward pair is already not bit-identical for the same reason
(`docs/gpu-kernel-efficiency.md`: *"the softmax denominator is reduced in tile
order, which is why the gate is 1e-5 relative rather than exact"* [M]). The
parity gate must therefore be the existing per-kernel tolerance
(`attention_real_shape_matches_cpu`, currently fwd 4.5e-7, dq 5.5e-7, dk 5.3e-7,
dv 4.7e-7 at seq 1024 [M]) and the whole-graph gate `gpu_train_parity`
(1.9e-4 logits, 5.1e-5 … 1.7e-4 gradient [M]).

### 3.2 `dQ` kernel — same tiles as the forward

One workgroup per `(q-block, head)`, `Br=16`, `Bc=64`, 256 lanes.

```
per tile:
  S   = Q Kᵀ                       (reads sK, Q registers)
  P   = exp(S - lse[row])          -> sP
  dP  = dO Vᵀ                      (reads sV, dO registers)
  Δ   = Σ_keys P·dP                (16-lane shuffle reduction)
  dS  = P ∘ (dP - Δ)               -> sD (overwrites sP)
  dQ += dS · K                     (reads sK, still staged)
  write dS to scratch              (P too, see below)
```

Traffic per application: K + V once = 3.27 GB, plus the `dS` write
`16 × 33.5 MB = 537 MB`. Against today's 77.3 GB + 2.7 GB scratch: **21×
less**. Barriers: 4 per tile (stage, P ready, Δ ready, dS→dQ) vs 6 per tile per
row today.

Shared memory, `Br=16, Bc=64`:

| buffer | bytes |
|---|---:|
| `sQ` | 3,328 |
| `sdO` | 3,328 |
| `sK` (alive to the dQ accumulation) | 13,312 |
| `sV` → `sdP` (V dead after dP) | 13,312 |
| `sP` → `sdS` (in place) | 4,096 |
| stats (`lse`, `Δ`) | 128 |
| **total** | **37,504 = 36.6 KB** |

Aliasing is used twice and both are safe: `dP` overwrites `V` after the `dO·Vᵀ`
dot, and `dS` overwrites `P` because `P` is dead once the elementwise product is
formed. `K` must not be aliased — it is still needed for `dQ`.

### 3.3 `dK`/`dV` kernel — key-block outer

One workgroup per `(k-block, head)`, `Br=16`, `Bc=64`; it loops over query
blocks and accumulates `dK`/`dV` in registers, writing each output element
exactly once, so **no atomics**.

```
persistent: sK, sV (this key block), dK/dV accumulators for 3 dims per lane
for each query block q:
  stage Q, dO tiles
  S   = Q Kᵀ ; P = exp(S - lse)          -> sP
  dP  = dO Vᵀ
  dS  = P ∘ (dP - Δ)                      -> sD
  dK += dSᵀ Q ;  dV += Pᵀ dO
```

Traffic per application: Q + dO read once per `(query block, key block)` pair =
0.82 GB, `P`+`dS` read 1.07 GB, `K`+`V` 25 MB. Barriers: 4 per q-tile.

Shared memory:

| buffer | bytes |
|---|---:|
| `sK` | 13,312 |
| `sV` | 13,312 |
| `sQ` | 3,328 |
| `sdO` | 3,328 |
| `sP` | 4,096 |
| `sD` | 4,096 |
| `lse`, `Δ` | 128 |
| **total** | **41,600 = 40.6 KB** |

`P` and `dS` cannot alias each other here: `dK` needs `dSᵀQ` and `dV` needs
`PᵀdO`, both after the elementwise product. 40.6 KB fits 48 KB with 7.4 KB to
spare; if the adapter reports less, `Br=8` drops `sQ`/`sdO`/`sP`/`sD` by half to
**34.1 KB**, and `Bc=32` drops it to **23.5 KB** for a 32 KB device.

### 3.4 Recompute strategy, and what it costs

Three strategies, and the difference is arithmetic, not taste:

| strategy | matmuls per (q,k) pair | backward FLOPs per step | scratch |
|---|---:|---:|---|
| **(A) materialise `P` and `dS`** (stage 2, recommended) | 5 | 1.03 TFLOP | `2 × 67 MB` per head-chunk; 128 MiB resident at `head_chunk=1` |
| **(B) recompute `S` in `dKdV`, write only `dS`** | 6 | 1.24 TFLOP (+20 %) | 64 MiB |
| **(C) no scratch: both kernels recompute** | 7 | 1.44 TFLOP (+40 %) | none |

Today's backward runs 5 matmuls and achieves 57.3 GFLOP/s for `bwd_a`'s three
[D]. At that rate the 1.44 TFLOP of (C) would take 25 s — **worse than today**.
(C) only pays if the tiled kernels reach ≥ 250 GFLOP/s, which is exactly the
number stage 1 must measure. Hence: **stage 2 keeps the scratch and the 5-matmul
count**; the scratch, already chunked and reused (`ATTENTION_SCRATCH_CAP =
64 MiB`, `src/autodiff/backward.rs:1799`), is not the problem — the traffic is.
(C) is the follow-up that deletes both buffers *after* the rate is known, and it
is the change that would let the backward run one dispatch per head instead of
32 per application.

Extra buffers, total: `lse` 256 KB, `probs`/`ds` unchanged at 128 MiB, `Δ` 0.
The 128 MiB scratch was already sized to fit (`ATTENTION_SCRATCH_CAP = 64 MiB`
per buffer, reused across layer applications), so this adds no allocation
pressure.

---

## 4. What WGSL and wgpu can and cannot do here

| capability | this tree | consequence for the design |
|---|---|---|
| **subgroups** | `Features::SUBGROUP` requested only when the adapter advertises it (`src/compute/pipeline.rs:333`); naga 29 rejects `enable subgroups;` but implements `subgroupMax`, `subgroupAdd`, `subgroupShuffle`, `subgroupShuffleDown` and the `subgroup_id` / `subgroup_invocation_id` / `num_subgroups` builtins (see the comment above `ATTENTION_FWD_SUBGROUP`). Wave32 on NVIDIA, wave64 on AMD, resolved at runtime through `num_subgroups`. | Row reductions are intra-warp and free of barriers. The design must not assume a 32-lane subgroup: the 16-lane row group is a *subset*, and its reduction must be an explicit xor-4 / shuffle-index loop, not `subgroupAdd` over the whole subgroup. |
| **shared memory** | `var<workgroup>` arrays only; no dynamic shared memory, no unions. The limit is `Limits::max_compute_workgroup_storage_size`, which this trainer requests by cloning the adapter's limits (`src/compute/pipeline.rs:237`, `349`). wgpu's portable default is 16 KB; the T4 advertises 64 KiB of shared/L1 per SM and the CubeCL spike measured `max_shared_memory = 65536` on the same card [M]. | Budget is 30–41 KB, so the path must be gated on the *reported* limit, with the 16 KB preset as the fallback. Aliasing is manual: one array, two accessors, a phase boundary and a barrier. |
| **`ldmatrix` / `mma`** | Not exposed. wgpu 29 has `Features::EXPERIMENTAL_COOPERATIVE_MATRIX` (it is in `src/compute/adapter.rs:112`), but it is disabled in `DeviceDescriptor` (`experimental_features: ExperimentalFeatures::disabled()`, `pipeline.rs:356`) and Naga's WGSL→SPIR-V cooperative-matrix path is the only route to `OpCooperativeMatrixMulAdd`. | No tensor cores through this path today. Even if the feature were enabled, the T4 (SM75) has **no f32 tensor core** and Vulkan cooperative matrix on Turing is not the path NVIDIA ships; the tree's own spike measured `select_cmma_tile` returning **none** for f32 and only f16 shapes for CMMA [M, cubecl-backend-spike §1.2]. Tensor cores here would require a different backend (CUDA/CubeCL), which is the case the spike closed at 1.30 TFLOP/s [M]. |
| **`cp.async` / TMA** | None. `Features` has no async copy; the CubeCL capability probe reported `copy_async = false` on the same T4 [M]. | K/V staging is a load → `workgroupBarrier` → use. The global-load latency of each tile is exposed unless a second buffer is prefetched into registers. Do not plan double buffering in the first version; hide latency with 2–3 resident workgroups instead. |
| **f16** | `Features::SHADER_F16` is advertised by the T4 and by the iGPU [M]. | Halves K/V, Q, `P` and shared memory and would roughly double the FMA rate, at a 1e-3 relative tolerance instead of 1e-5 and a change to the precision contract. Out of scope for the first three stages; it is stage 4. |
| **profiling** | `FERRISRES_KERNEL_PROFILE=1` gives per-kernel GPU ms and GFLOP/s (`src/compute/profile.rs`), on `TIMESTAMP_QUERY_INSIDE_PASSES`. | There are **no** sector, bank-conflict, occupancy or issue counters: Naga→SPIR-V gives no profiler hooks through Vulkan here. Every hypothesis in §5 is settled by A/B timing only, which is why the plan interleaves runs and takes medians. |

---

## 5. Expected impact

### 5.1 Traffic and barriers, current vs tiled

Per attention application, forward, `Br=16`, `Bc=64`:

| | current | tiled | ratio |
|---|---:|---:|---:|
| workgroups | 65,536 | 4,096 | 16.0× |
| KV tile iterations | 2,129,920 | 133,120 | 16.0× |
| `workgroupBarrier()` | 12,779,520 | 399,360 | **32.0×** |
| K+V issued global bytes | 51.55 GB | 3.27 GB | **15.8×** |
| FLOPs | 25.78 GFLOP | 25.78 GFLOP | 1.0 |
| arithmetic intensity | 0.50 FLOP/B | 7.88 FLOP/B | 15.8× |

Per step (×16): barriers 204.5 M → 6.39 M; K+V 824.8 GB → 52.3 GB.

Backward, per application: issued bytes 77.3 GB (`bwd_a`) + 52.6 GB (`bwd_b`) +
2.7 GB scratch = 132.7 GB today → 3.27 + 0.54 (`dS` write) + ~1.9 (`dKdV`) ≈
**5.7 GB** tiled, a **23×** reduction, at the same 5-matmul FLOP count.

### 5.2 Two bounds, and a defensible estimate

The forward at 4.6 s per step is 89.7 GFLOP/s. The tiled kernel has two
candidate ceilings:

* **Memory**: 52.3 GB per step. At the 180 GB/s of issued traffic the current
  kernel sustains, that is **0.29 s**; at DRAM bandwidth 320 GB/s, 0.16 s. Not
  binding.
* **Compute**: 412 GFLOP per step. At a hand-written f32 SIMT rate of
  250–600 GFLOP/s (3–7 % of the T4's 8.1 TFLOP/s peak; the tree's f32 SGEMM
  measured 32–64 GFLOP/s on a much weaker iGPU [M] and 526–1008 GFLOP/s for a
  tiled f32 kernel on the T4 [M]), that is **0.7–1.6 s**.

So the forward should land at **0.7–1.7 s, i.e. 2.7–6.6× better**, and the
honest central estimate is **~1.2 s (3.8×)**. `attention_bwd_a` moves 77.3 GB
today at ~115 GB/s implied; tiled it moves 3.8 GB and does 619 GFLOP, so it is
compute-bound at **1.0–2.5 s (4–10×)**, central **~1.7 s**. `attention_bwd_b`
is smaller on both axes and should follow.

| scenario | attention fwd | `bwd_a` | attention total | step | tok/s |
|---|---:|---:|---:|---:|---:|
| today [M] | 4.6 s | 10.8 s | ~15.4 s | 27.4 s | 149 |
| conservative (2×) | 2.3 s | 5.4 s | 7.7 s | ~19.7 s | ~207 |
| central (3.8×/6×) | 1.2 s | 1.8 s | 3.0 s | **~15.0 s** | **~272** |
| optimistic (6.6×) | 0.7 s | 1.3 s | 2.0 s | ~14.0 s | ~292 |

The step estimate assumes the non-attention 12.0 s is unchanged, which is
testable and is the only assumption in the table that the experiment does not
have to earn [I].

### 5.3 What must be measured, not assumed

1. **`max_compute_workgroup_storage_size` as the device reports it.** The
   startup trace logs `max_buffer_size` and `max_storage_buffer_binding_size`
   but not the workgroup storage limit; add it to that one `tracing::info!`
   line before writing any shader, because the 48 KB assumption is the design's
   only hardware premise.
2. **Whether the current kernel is sector-bound or barrier/issue-bound.** This
   decides whether the 16× traffic cut or the 32× barrier cut is doing the work,
   and therefore whether `Br=16` is the right size. Cheap discriminator: a
   shim kernel that keeps one row per workgroup but stages the K tile into
   shared memory (removing the lane-per-key sector pattern) changes only the
   sector hypothesis. If it gains < 10 %, sectors are not the limit and the
   tiling's barrier cut is the whole win; if it gains 2×, expect the upper half
   of §5.2.
3. **The achieved GFLOP/s of the tiled forward** (`profile.rs` prints GFLOP/s
   for matrix-shaped passes; the attention passes currently print `–`, so the
   doc's formula `2·P·2d·H / time` must be computed in the A/B script instead).
   Stage 3's decision (scratch vs recompute) depends on this number alone.
4. **Occupancy effect of 30–41 KB of shared memory.** If the driver schedules
   one workgroup per SM at `Br=16`, latency hiding collapses and the tile is
   too big for the machine. Watch for a tiled kernel that is *slower* at
   `Br=16` but faster at `Br=8`; that is occupancy, not the algorithm.

---

## 6. Staged experiment plan

Every stage runs on the T4 in **one session**, alternating baseline and
candidate runs, three repetitions, median reported. The tree's own spike notes
that the same shape varied by **up to 1.9×** between two runs on a shared T4
with no clock lock [M, cubecl-backend-spike §1.2 caveat], so a single run cannot
support a 2× claim. A stage whose median lands between 1.8× and 2.2× is recorded
as **inconclusive** and re-run, never as a pass: the gate is deliberately close
to the observed drift, and calling that a win is how a 27.4 s step becomes a
31 s step nobody can explain.

The bench binary is the production step, not a microbenchmark:

```bash
FERRISRES_KERNEL_PROFILE=1 \
FERRISRES_BENCH_SEQ=4096 FERRISRES_BENCH_PRECISION=f32 \
FERRISRES_BENCH_STEPS=5 FERRISRES_BENCH_WARMUP=1 \
  cargo run --release --example gpu_train_bench
```

It prints `total / fwd / bwd / acc / adam / reset / loss` per step, `tokens/s`,
and (with the profile on) a per-kernel table with `calls`, `ms/call` and
GFLOP/s. The A/B driver already in the tree,
`scripts/kaggle/attention_ab/train_attention_ab.py`, parses exactly this output
and gates on `attention_fwd` and `attention_bwd_a` `ms/call` — extend its
`CONFIGS` to `("seq4096_f32", 4096, "f32", False)` rather than writing a new
harness.

### Stage 0 — baseline and premise (0.5 day, no kernel change)

Record, on the campaign pin and on the design branch, the same shape:

* per-call `attention_fwd`, `attention_bwd_a`, `attention_bwd_b` and their
  `calls` count (expect 16, 16, 16);
* step total, tokens/s;
* `max_compute_workgroup_storage_size` and `SUBGROUP` as reported;
* the parity table (`kernel_efficiency_parity`, `gpu_train_ops`,
  `gpu_train_parity` ignored test).

**Pass**: 16 calls each, `attention_fwd` 287.5 ± 10 % ms/call, `attention_bwd_a`
675 ± 10 % ms/call, step 27.4 ± 10 % s, and all parity gates green. **Fail**:
the profile does not reproduce → stop; the design's premise is wrong.

### Stage 1 — tiled forward only (3–5 days)

`ATTENTION_FWD_TILED` (or the shader-selection branch of §2.6), `lse` written,
backward untouched. Correctness first, on lavapipe and the T4: relative L2
≤ 1e-6 against the current kernel at `seq 1024, 16 heads, d 48`, and against
the CPU oracle at `seq 1/2/17/64/128`.

Decision, on `attention_fwd` `ms/call` at seq 4096, median of 3 interleaved
runs:

| result | verdict |
|---|---|
| ≤ 72 ms/call (≥ 4×, ≤ 1.15 s/step) | **continue**, and try `Br=32` next |
| 72–144 ms/call (2–4×, ≤ 2.3 s/step) | **continue** with the backward |
| 144–205 ms/call (1.4–2×) | **reconsider**: try `Bc=32`/`Br=8` for occupancy before writing the backward |
| > 205 ms/call (< 1.4×) | **stop**. The rewrite is not paying; keep the kernel and spend the effort on the sliding-window policy the spike recommended |

Step-level weak gate: total ≤ 25.2 s and tok/s ≥ 162 (an 8 % step win, i.e. the
forward win is visible end-to-end and not eaten by a slower launch pattern).

### Stage 2 — tiled backward A with `lse` (3–5 days)

`dQ` kernel of §3.2, keeping the `probs`/`ds` scratch and `head_chunk=1`.
Gates, median of 3:

| result | verdict |
|---|---|
| `bwd_a` ≤ 337 ms/call (≥ 2×) and dq rel ≤ 1e-5 | **continue** to stage 3 |
| 337–470 ms/call (1.4–2×) | **continue**, but keep the 5-matmul scratch path and do not attempt option (C) (§3.4) |
| > 470 ms/call | **stop** the backward; ship the forward win |

### Stage 3 — tiled `dKdV`, then the scratch decision (3–5 days)

`dK`/`dV` kernel of §3.3 with the same tiles. Then, only if `bwd_a+bwd_b`
≥ 3× today (≥ 3.6 s combined), evaluate option (B)/(C) of §3.4 using the
measured rate: option (C) costs +40 % backward FLOPs and is only viable at
≥ 250 GFLOP/s.

Combined gate: **step ≤ 18 s (1.5×) and tok/s ≥ 225**, with the whole-graph
parity gate unchanged (1.9e-4 logits, ≤ 1.7e-4 gradients) and a 20-step loss
curve that tracks the baseline within the bench's own run-to-run spread.

### Stage 4 — only after 1–3 land

f16 K/V/Q/P (halves every buffer and traffic number, tolerance 1e-3), and
skipping the GQA expansion for attention so one KV head is read once instead of
16 copies being read 16 times. Both change the precision or graph contract and
are out of scope for the campaign decision.

**Total: 10–15 kernel-days**, i.e. longer than the 45 h campaign itself. That is
the central scheduling risk (§7.3), not a footnote.

### Recommendation

Run stage 0 now — it costs half a day and it either confirms the premise or
kills the design. Fund stages 1–3 as one unit only if stage 1 clears 2×,
because a forward-only win of 3.4 s does not justify carrying two attention
paths through a campaign. If the choice is between this rewrite and the 45 h
run, run the campaign first on the current kernel: the campaign's value is
known and the rewrite's is not, and 10–15 kernel-days cannot be recovered from
45 hours of quota.

---

## 7. Risks

### 7.1 Numerical parity with the current causal mask and softmax

The change touches the two places the project has already had to gate: the
summation order of the softmax denominator, and the exact set of keys a row
sees. `lse` from the forward changes `P` in the last bits relative to today's
`bwd_a` recompute; the tiled mask must reproduce `s <= t` for every row of
every tile, including the last partial tile at `t = 4095` and the `t < Br`
first block where most of the tile is masked. A mask bug is silent: it trains a
slightly different model and the loss curve still goes down. Mitigation: the
existing per-kernel parity tests plus a *new* test that compares the tiled
kernel to the current kernel at `seq 1024` and at `seq 4096` on 16 heads, with
the masked-tile boundaries (`t = 15, 16, 63, 64, 4095`) explicit, before any
timing is taken.

### 7.2 RiRoPE `block_size` compatibility

Production is `block_size = 0` [M], but the parameter is live: `gpu_trainer`
passes `rope_block` straight into `attention_forward_block` and the graph node,
and the 45 h notes record a `BlockLocal 8` arm that was trained and rejected
[M, `docs/45h-campaign-status.md`]. A tiled kernel that assumes plain causal
would silently train the wrong mask the moment `--rirope-block-size` is set,
and the loss would still improve. Mitigation: the tiled path is disabled unless
`block_size == 0`, the dispatch asserts that, and a unit test dispatches
`block_size = 8` and confirms the old kernel ran.

### 7.3 An unmeasured rewrite ahead of a 45 h campaign

The campaign is 45 hours of quota on the current 27.4 s step, and 10–15
kernel-days of work is not measurable until it runs on the same T4. Three ways
this costs more than it returns:

(a) the tiled kernel is only 1.4–2× and the step gain is under 10 %, in which
case the campaign should have run first;
(b) the forward lands and the backward does not, so the tree carries two
attention paths and two parity surfaces into a campaign — the exact shape of
risk that produced the 4.6 s/10.8 s profile in the first place;
(c) a tiled kernel passes at seq 1024 and regresses at 4096, because a bigger
tile (`Br=32` is 2,048 workgroups) plus 30–41 KB of shared memory leaves one or
two resident workgroups per SM, and the latency hiding that 65,536 short
workgroups provided disappears.

Mitigation: stage 1 is a self-contained, reversible forward-only change behind
one switch, its stop gate is explicit, and the recommendation below is to run
the campaign on the stage-1 result rather than wait for stages 2–3.

Secondary risks worth naming now: 30–41 KB of shared memory may cost a
workgroup per SM (occupancy, not algorithm, and the main reason `Bc=64`
regressed in the reference [M]); and no counter exists for bank conflicts or
sectors in this stack, so tuning is A/B only, at ~20 min build + ~3 min run per
point on the Kaggle image [M, cubecl-backend-spike §1.1].

---

## 8. Arithmetic

`N = 4096`, `H = 16`, `d = 48`, `b = 4`, `A = 16` applications per step.

```
pairs            P = N(N+1)/2                      = 8,390,656
per head/tensor      P·d·b                          = 1.611 GB
per app/tensor        × H                           = 25.78 GB
forward FLOPs (per app)   P·2d·2 (QK, PV) · H        = 25.78 GFLOP
backward FLOPs (per app)  P·2d·H · 5 matmuls         = 64.4 GFLOP
current tiles/head    Σ_{t<N} ceil((t+1)/64)         = 133,120
current barriers/app  tiles · H · 6                  = 12,779,520
current KV/app        P·H·d·b·2                      = 51.55 GB
tiled tiles/head      Σ_{q<N/16} ceil((q·16+16)/64)  = 8,320
tiled barriers/app    tiles · H · 3                  = 399,360
tiled KV/app          tiles·H·Bc·d·b·2               = 3.27 GB
implied fwd rate      412.4 GFLOP / 4.6 s            = 89.7 GFLOP/s
implied bwd_a rate    618.6 GFLOP / 10.8 s           = 57.3 GFLOP/s
```

---

## 9. What is not verified here

* No kernel was written or run for this document. Every "expected" number in
  §5.2 is arithmetic on the supplied profile plus the tree's measured SGEMM
  rates; none of it is a measurement of a tiled attention kernel.
* The 48 KB shared-memory figure is inferred from the T4's 64 KiB shared/L1 and
  the wgpu limit clone in `pipeline.rs`; it has not been read from
  `device.limits()` on the campaign device. Stage 0 does that.
* The sector-amplification hypothesis in §1.2 is explicitly unmeasured, and
  §5.3.2 gives the experiment that settles it.
* Occupancy at 30–41 KB is not modelled: `wgpu` exposes no occupancy query and
  the design does not claim a resident-workgroup count.
* Nothing here changes the training, checkpoint, export or RiRoPE contract; the
  only interface additions are one `lse` buffer in the attention forward and one
  dispatch switch.
