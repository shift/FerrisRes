# Expandable MoE with overlaid external experts

Status: **design + CPU prototype.** The routing prototype lives in
`src/model/moe_routing.rs` (`ExpertKey`, `ExpertRegistry`,
`route_with_registry`, `plan_expansion`). No GPU MoE kernel is changed.

The goal is to let a base model's MoE grow with experts trained elsewhere and
let the router address them by content:

```text
base checkpoint ──> load ──> expand expert tensor + gate rows ──> serve
                                  ▲
overlay manifest ─────────────────┘  (expert blocks + provenance + keys)
```

---

## 1. Merging self-trained work onto base models

### What already exists

**Weights overlay (`ferrisres.overlay.v1`)** — `src/overlay/`
(`manifest.rs`, `apply.rs`, `gate.rs`, `gguf.rs`, `lowmem.rs`; docs:
`docs/overlay.md`).

- A manifest is bound to **one exact base**: `base.sha256`, `base.bytes`,
  `base.format` (`safetensors` or `gguf`), and for GGUF the quant type of every
  edited tensor.
- `deltas[]` are sparse element-wise additions: `tensor`, `dtype` (`f32`/`f16`),
  `offset_elements`, `length`, `file`, `sha256`. Offsets are in elements, never
  bytes.
- `verify()` refuses, before serving: base hash/length mismatch, unknown
  tensor, out-of-bounds or overflowing range, dtype-family mismatch, delta file
  hash/size mismatch, overlapping ranges, non-finite delta values, and a GGUF
  quant-type mismatch.
- `overlay apply` copies the safetensors header byte-for-byte and rewrites only
  the affected element ranges, then writes a derived manifest bound to the
  output's new hash.
- The load-time gate (`overlay-v1`) runs on the *applied* model before the port
  is bound: format, tool-call, refusal, degeneration and `ppl_ceiling`
  (`PPL_CEILING_RATIO = 1.10` over the base's recorded perplexity). A manifest
  claim never substitutes for the run; `serve --overlay` defaults to
  `--overlay-eval required`.

**LoRA adapters** — `src/training/lora.rs` (`LoraConfig`, `LoraLayer`), merged
at load time (`--lora-path`, dequantize → merge → re-quantize) with
`merge_lora_into_expert` / `merge_lora_into_linear` in
`src/model/cpu_block_attn_res.rs`. LoRA is a low-rank delta on existing
weights; it cannot introduce a new expert.

### What is missing

- **Expert-level overlay entries.** `Delta` addresses an element range inside
  an existing tensor. There is no way to say "this expert is new" or "replace
  expert 7 of layer 3", and no provenance beyond the base hash and delta file
  hash (no source checkpoint, corpus id, or per-expert training metadata).
- **A full-checkpoint merge command.** `overlay apply` merges deltas into one
  safetensors file, but nothing merges a *trained checkpoint* (which may have
  more experts, a wider router, and a different config JSON) onto a base. LoRA
  merge is an inference-time path, not a checkpoint-producing command.

The design below adds both, while keeping the v1 contract intact for
manifests that do not use them.

---

## 2. Expandable MoE

### How `MoELinear` stores experts

`src/model/moe_linear.rs`:

- `gate_proj: Linear` is the dense router: **`hidden_dim → route_count`**
  (`route_count = num_experts + skip_expert`). With a skip class the gate has
  one bias row; the skip logit is `skip_bias`.
- f32 experts are two flat GPU buffers:
  - `expert_up_weights`: `[num_experts, intermediate_dim, hidden_dim]`
  - `expert_down_weights`: `[num_experts, hidden_dim, intermediate_dim]`
  - Expert `e` starts at `e * intermediate_dim * hidden_dim` elements
    (`upload_f32_experts`, `swap_expert`).
- Packed 2-bit experts (`src/model/moe_packed.rs`,
  `PackedMoEExperts` / `PackedExpertMatrix`): per expert and projection,
  `ceil(rows*cols/4)` packed bytes plus one `f32` absmean scale per
  `block_size` weights, concatenated into `packed_up_weights`,
  `packed_down_weights`, `packed_up_scales`, `packed_down_scales`.
- `forward()` allocates scratch by `batch_size × route_count` and
  `batch_size × top_k`, dispatches top-k over `routes = route_count`, then the
  expert gather over `ne = num_experts`. The GPU kernels
  (`MoEGatingOp`, `MoEExpertOp`, `MoePackedExpertOp`) index expert slices by
  id; the expert count is a launch parameter.
- `num_experts` and `route_count` are fixed at construction. There is no grow
  API today.

Checkpoint tensors (`src/model/checkpoint.rs`):
`layers.{i}.moe.router [num_experts, hidden_dim]` and
`layers.{i}.moe.expert.{e}.{gate,up,down}`; `LayerConfig` persists
`num_experts`, `top_k` and `moe_renormalize_topk`.

### Why expansion is dim-0 growth plus gate rows

An expert is one slice along dim 0 of the expert tensor; the router is one row
per expert. Appending `added` experts therefore means:

```text
expert_up:   [old, inter, hidden] -> [old + added, inter, hidden]
expert_down: [old, hidden, inter] -> [old + added, hidden, inter]
gate_proj:   [old (+ skip), hidden] -> [old + added (+ skip), hidden]
```

`plan_expansion(old, added)` returns
`ExpansionPlan { old_experts: old, new_experts: old + added, gate_rows_added: added }`.
For the packed format the same growth is `added` new `PackedExpertMatrix`
slices plus their scales; the concatenated buffer layout must be rebuilt
because each expert's byte stride is fixed by its padded size.

Two wrinkles:

1. **The skip row moves.** `route_count = num_experts + skip` and the skip
   index is `num_experts`, so new gate rows must be inserted *before* the skip
   row (and the skip bias rewritten at its new offset), not appended after it.
2. **The gate row can be cold or warm.**
   - *Cold*: zeros. The expert is only selected if its logit beats others; with
     softmax over the selected top-k it may never be explored. Useful with a
     key embedding (section 3): the cosine term can admit the expert even while
     its gate row is zero.
   - *Warm*: copy (or average) the gate row of an existing expert, optionally
     scaled. This starts the new expert from a known-good region of router
     space; the scale controls how strongly it competes at step 0.

The plan is CPU-side arithmetic; applying it is where GPU buffers, kernel
launch parameters and checkpoint naming must all agree (section 5).

---

## 3. Dynamic lookup: registry-augmented routing

Prototype (`src/model/moe_routing.rs`):

```rust
pub struct ExpertKey { pub expert: usize, pub key: Vec<f32> }
pub struct ExpertRegistry { /* sorted by expert id */ }
impl ExpertRegistry {
    pub fn insert(&mut self, key: ExpertKey);       // replaces same expert
    pub fn len(&self) -> usize;
    pub fn key_for(&self, expert: usize) -> Option<&[f32]>;
    pub fn nearest(&self, hidden: &[f32], top_n: usize) -> Vec<(usize, f32)>;
}
pub fn route_with_registry(
    cfg: &MoeRoutingConfig, logits: &[f32], hidden: &[f32],
    registry: &ExpertRegistry, beta: f32,
) -> RoutingDecision;
```

- Augmented logit: `logits[e] + beta * cosine(hidden, key_e)` when expert `e`
  has a key, `logits[e]` otherwise. Top-k selection and softmax weights are
  exactly the existing `route()` logic, and the skip route is never keyed.
- `beta == 0.0` or an empty registry short-circuits to `route(cfg, logits)`, so
  historical routing is **bit-identical**.
- `nearest` orders by descending cosine and breaks ties by **ascending expert
  id**; `insert` keeps one key per expert in sorted order, so repeated calls
  are deterministic. Zero-norm, width-mismatched or non-finite keys score
  `0.0` instead of poisoning the router.

**Where keys come from.** A key can be initialised as the centroid of the
hidden states a expert already routes: run a calibration corpus, collect
`hidden` for every token whose top-k contains expert `e`, average (optionally
L2-normalise), and insert. Experts that never activate get no key, or a key
from their gate row projected into hidden space. `beta` is a schedule: 0 while
calibrating, then a small value; the gate rows and keys can later be trained
jointly. Cost is one `hidden_dim` vector per keyed expert per layer (e.g. 8 KiB
at hidden 2048 in f32), negligible next to the expert weights.

**Relation to Co-LMLM.** This is the same continuous-query idea as Co-LMLM
(arXiv 2607.07707) applied to experts: instead of addressing an expert by a
discrete row index, the router queries it with a continuous vector and scores
by similarity. The prototype keeps the discrete gate as the prior and adds the
continuous term as a residual, which is why `beta = 0` is exactly the old
router.

---

## 4. Overlay integration sketch

Extend the manifest with an optional expert-block list (serde default, so v1
manifests without it are unchanged):

```json
{
  "format": "ferrisres.overlay.v1",
  "base": { "sha256": "…", "bytes": 5033557096, "format": "safetensors" },
  "deltas": [ … ],
  "expert_blocks": [
    {
      "layer": 3,
      "expert": 8,
      "operation": "append",
      "source": {
        "checkpoint": "runs/exp-a/model.safetensors",
        "sha256": "…",
        "corpus_id": "corpus-45h-v3",
        "trained_at": "2026-12-18T…Z"
      },
      "up":   { "file": "l3.e8.up.f32",   "sha256": "…", "shape": [12288, 1536] },
      "down": { "file": "l3.e8.down.f32", "sha256": "…", "shape": [1536, 12288] },
      "gate_row": { "mode": "warm", "from_expert": 2, "scale": 1.0 },
      "key": { "file": "l3.e8.key.f32", "sha256": "…" }
    }
  ],
  "eval": { … }
}
```

**Load-time validation** (before any weight is uploaded):

1. Existing v1 checks first: manifest structure, base hash/length/format,
   delta files, dtype families, bounds, overlaps.
2. `expert_blocks` are grouped by layer; each layer must have a MoE config and
   the base's `num_experts` must match the checkpoint's `LayerConfig`.
3. Appended expert ids are contiguous from `base_num_experts` (or an explicit
   `operation: "replace"` names an existing id); duplicates are refused.
4. Each block's `up`/`down` element count equals `inter_dim × hidden_dim` and
   `hidden_dim × inter_dim` for that layer; every value is finite; file hashes
   and sizes match.
5. Each key width equals `hidden_dim`; each `gate_row.from_expert` is in range.
6. After expansion: `route_count == new_num_experts + skip`; the skip row is at
   the new index; the packed byte layout is recomputed and its length matches.
7. The expanded model (or each expert block plus the new gate rows) is hashed;
   the derived manifest records the new base hash, so the result is
   reproducible and re-verifiable.
8. The `overlay-v1` gate runs on the expanded model against the base's
   recorded perplexity before the port binds.

**Backward-compatibility caveat:** serde ignores unknown fields by default, so
an old binary would silently skip `expert_blocks`. A manifest that carries
them must therefore be rejected by old readers: bump the format string (e.g.
`ferrisres.overlay.v2`) or add a required-capability field that v1 validation
refuses.

---

## 5. Limitations and what a real implementation needs

- **GPU expert buffers are fixed at construction.** `MoELinear::new_with_options`
  sizes `expert_up_weights`/`expert_down_weights` (or the packed buffers) from
  `num_experts`; there is no grow/reallocate path. A real implementation needs
  a `grow_experts(added, gate_rows)` that reallocates, copies old slices,
  re-uploads the gate matrix and rebuilds packed offsets.
- **Kernel dispatch over a dynamic expert count.** The CPU prototype only
  plans; the GPU path passes `ne`/`routes` as `u32` launch parameters and the
  gather kernel indexes expert slices by id. Dispatch, bounds checks and the
  packed kernel's per-expert stride must be audited for a count that changes
  between construction and forward; this prototype deliberately does not touch
  those kernels.
- **Checkpoint format version bump.** Safetensors tensor names plus the JSON
  `LayerConfig` (`num_experts`, `top_k`) carry no format version. A checkpoint
  with more experts and a wider `moe.router` is only distinguishable by shape
  validation; a version/capability field is needed so old readers refuse
  instead of misinterpreting.
- **Packed layout rebuild.** `PackedMoEExperts` stores one matrix per expert;
  appending requires re-concatenating up/down bytes and scales and recomputing
  the padded strides, not just extending a buffer.
- **Routing quality.** New experts start cold: gate rows need training or
  warm-starting, `beta` needs calibration, keys drift as the model changes, and
  load balancing across a larger expert set is unaddressed. Any change to
  routing must re-run the eval gate.
- **Memory.** One f32 expert costs `2 × inter × hidden × 4` bytes (at
  inter 12288, hidden 1536 ≈ 144 MiB); the packed format is ~0.27 B/weight
  (~15× smaller). Expansion is cheap on disk only if the packed path is used.
- **Provenance.** The overlay v1 provenance is a base hash plus delta hashes;
  expert blocks need per-source checkpoint hash, corpus id and training
  metadata to be auditable.
