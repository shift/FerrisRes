# Expert packaging: disconnected training, portable artefacts, and merge

Status: **design + prototype, 2026-12-19.** The format prototype is
`src/model/expert_artifact.rs` (`ferrisres.expert.v1`). Training, packing and
merging are design only; no CLI command is wired by this document.

An MoE expert can be trained away from its base model, shipped on its own, and
later overlaid onto a compatible base. This document fixes the lifecycle:
what an expert is, why its router row has to travel with it, how it is
packaged, and how a merge is validated.

## What an expert is in this codebase

A CPU MoE layer is `CpuMoELayer` in `src/model/cpu_moe.rs`:

- `expert_gate`, `expert_up`, `expert_down: Vec<TernaryExpert>` — one entry
  per expert, each `TernaryExpert` being `{-1, 0, +1}` values with one absmean
  `scale`, `rows` and `cols`;
- `gate_weights: Vec<f32>` — the router, kept in f32 because it is small and
  trainable;
- `top_k`, `skip_bias`, optional EDA router
  (`src/model/eda_router.rs`), and `packed_experts: Option<PackedMoEExperts>`
  when the 2-bit packed path is enabled (`src/model/moe_packed.rs`).

The checkpoint convention (`src/model/checkpoint.rs`) names them

```text
layers.{i}.moe.router          [num_experts, hidden_dim]
layers.{i}.moe.expert.{e}.gate [inter_dim, hidden_dim]
layers.{i}.moe.expert.{e}.up   [inter_dim, hidden_dim]
layers.{i}.moe.expert.{e}.down [hidden_dim, inter_dim]
```

so an expert is exactly four things: three FFN matrices, one router row. A
portable expert adds a fifth: a routing **key**, the direction in hidden space
that identifies which tokens the expert is for.

Routing is top-k over the router logits (`src/model/moe_routing.rs`,
`route`/`RoutingDecision::combine`). The skip route is just another class; it
does not change the argument below.

## 1. Disconnected training

The base is frozen. Only one expert is trained:

| component | trained? | representation |
|---|---|---|
| base attention / norms / other experts | no | existing ternary weights |
| expert `gate`, `up`, `down` | yes | f32 master → ternary `TernaryExpert` |
| expert router row | yes | f32 `gate_row` |
| routing key | derived | centroid of routed hidden states |

Reuse the existing machinery rather than adding a new trainer:

- `src/training/lora.rs` already targets MoE modules by name with a wildcard:
  `LoraConfig::is_target` matches `moe.expert.*`, and `LoraLayer` keeps
  `A`/`B` f32 adapters plus gradient accumulators around frozen base weights.
  The disconnected run attaches adapters only to the new expert's `gate`,
  `up`, `down` and to its router row.
- `src/training/f32_trainer.rs` is the CPU reference transformer with a
  hand-written backward pass and `Adam`; it is the natural gradient path for a
  pure-CPU prototype.
- `src/training/export.rs` already maps the trainer's internal layout
  (`[in, out]` linear weights) onto the loader convention (`[out, in]`). The
  expert packer applies the same transpose per tensor and records the loader
  order in the artefact.

### Why the gate row must be trained with the expert

Routing is `softmax` over router logits, then top-k. A token reaches expert
`e` only if `e`'s logit is among the top-k. If the new expert's row stays at
its initialisation while the FFN is trained, one of two things happens:

1. the row produces low logits and the expert is never selected, so its FFN
   receives **no gradient at all** and the training run silently does nothing;
2. the row produces high logits but was not trained, so the expert attracts
   tokens it cannot model, and the base's own experts lose traffic they were
   trained to serve.

The gate row is the expert's only admission mechanism. Training it jointly
with the FFN (same step, same loss, plus a load-balancing auxiliary term) is
what makes the expert receive the tokens it is being trained on. The
`gate_row` is therefore part of the artefact, not a merge-time detail.

The routing **key** is recorded alongside: the mean (L2-normalised) of the
hidden states that selected this expert during training. It seeds the gate row
at merge time (`logit(token) ≈ key · hidden`), which avoids a cold router, and
it is the reference for detecting key drift later.

## 2. Packaging: `ferrisres.expert.v1`

`src/model/expert_artifact.rs` prototypes the manifest:

```json
{
  "format": "ferrisres.expert.v1",
  "name": "code-reasoning",
  "expert_index": 3,
  "gate_row": [0.25, -0.5, 0.75, 0.0],
  "key": [1.0, 0.0, -1.0, 0.5],
  "tensors": [
    {"name": "layers.0.moe.expert.3.gate", "shape": [6, 4], "sha256": "…", "dtype": "f32"},
    {"name": "layers.0.moe.expert.3.up",   "shape": [6, 4], "sha256": "…", "dtype": "f32"},
    {"name": "layers.0.moe.expert.3.down", "shape": [4, 6], "sha256": "…", "dtype": "f32"}
  ],
  "provenance": {
    "source_checkpoint_sha256": "…",
    "base_model_sha256": "…",
    "corpus_id": "corpus-code-v3",
    "trainer": "lora",
    "created": "2026-12-19T00:00:00Z"
  }
}
```

The manifest carries no weights. Each `tensors[]` entry is a hash-bound
reference to one flat little-endian payload file stored beside the manifest,
the same storage rule the overlay already uses in `src/overlay/manifest.rs`
(one raw file per entry, dtype-bound). This keeps the JSON small, makes
deduplication trivial (identical payloads have identical hashes) and lets a
consumer verify each tensor before reading it.

`ExpertArtifact::validate()` enforces, without touching payload bytes:

- `format` is exactly `ferrisres.expert.v1`;
- `name` is non-empty, `gate_row` and `key` are non-empty, finite, and the
  same length (both live in hidden space);
- at least one tensor, unique non-empty names, non-empty shapes with no zero
  dimension and no `usize` overflow;
- every tensor `sha256`, `provenance.base_model_sha256` and
  `provenance.source_checkpoint_sha256` is 64 lowercase hex characters;
- per name prefix, `gate` and `up` share a shape and `down` is its transpose.

`matches_base(base_sha256)` binds the artefact to a base **family**.
`fingerprint()` is a SHA-256 over length-prefixed content fields (floats by bit
pattern, tensors sorted by name, provenance excluded) so two packagings of the
same expert fingerprint identically while a timestamp or corpus rename does
not change identity.

## 3. Merge / overlay

Merging an expert into a base MoE means growing both parallel arrays:

```text
experts:  expert_gate/up/down: [E]        -> [E + 1]        (append along dim 0)
router:   gate_weights:        [E, hidden] -> [E + 1, hidden] (append one row)
config:   num_experts:          E          -> E + 1
```

- Expert tensors: each `TernaryExpert` is `[inter, hidden]` (or
  `[hidden, inter]` for `down`), so appending is a `Vec::push` in
  `CpuMoELayer`. The packed 2-bit path (`PackedMoEExperts`) appends its packed
  bytes and scales the same way.
- Router: the persisted convention is `[num_experts, hidden_dim]` and
  `src/model/cpu_block_attn_res.rs` consumes it expert-major
  (`gate_weights[e * hd + d]`), so a new expert is one appended row. Note that
  the trainer-side `CpuMoE::router_logits` calls `matmul(input, gate_weights,
  seq, hidden, experts)` with the opposite `[hidden, experts]` layout; the
  packer records the layout in provenance and the merge transposes explicitly
  instead of hoping.
- `top_k` is unchanged. With renormalisation on, adding an expert changes the
  softmax denominator and therefore the weights of existing experts even before
  the new one is selected; the gate is what catches a regression.

The merged model is a **new base file**, not a delta: `ferrisres.overlay.v1`
deltas are sparse element-wise edits into existing tensors
(`Delta { tensor, offset_elements, length, … }`) and cannot add a tensor or grow
a dimension. Validation therefore uses the overlay's *evidence* half:

1. write the merged safetensors + JSON config;
2. hash the merged file and record it as the new `BaseRef { sha256, bytes,
   format: "safetensors" }` in a derived manifest
   (`OverlayManifest::derived_from` already exists for exactly this);
3. run the `overlay-v1` gate (`src/overlay/gate.rs`, deterministic,
   temperature 0) on both the base and the merged model and store the result
   as `OverlayEval { ppl, base_ppl, cases, applied_tensors, … }`;
4. refuse to serve if any behavioural case fails or
   `ppl > PPL_CEILING_RATIO * base_ppl` (`PPL_CEILING_RATIO = 1.10` in
   `src/overlay/manifest.rs`).

If a future overlay version supports tensor append, the expert manifest can be
folded directly into a delta manifest; until then the eval gate is the
contract that makes the merge safe.

## 4. CLI sketch (design only, not wired)

```text
# 1. Disconnected training: freeze the base, train one expert + its gate row.
ferrisres expert train \
    --base model.safetensors \
    --expert-id 3 \
    --corpus data/code.jsonl \
    --rank 8 --steps 2000 \
    --out runs/exp3/

# 2. Package: hash the payloads, derive the key, write the manifest.
ferrisres expert package \
    --checkpoint runs/exp3/final.frtrain \
    --base model.safetensors \
    --out exp3.expert.json

# 3. Merge: append the expert and its gate row, then evaluate.
ferrisres expert merge \
    --base model.safetensors \
    --expert exp3.expert.json \
    --out merged.safetensors \
    --manifest merged.overlay.json \
    --eval required
```

`train` writes an `FRTRAIN1` checkpoint (`src/training/export.rs` is the
existing reader), `package` writes the manifest plus one payload file per
tensor, and `merge` writes the merged model and a derived overlay manifest with
gate evidence. All three are CPU-only in this design.

## 5. Limitations

- **Router cold-start.** A fresh gate row competes with rows that have been
  trained for the whole base run. Initialising from the key gives a plausible
  direction but not calibrated scale; the expert can still lose every top-k
  contest. Mitigations (a temporary logit bias, soft routing during warm-up,
  load-balance loss) are training policy, not format.
- **Key drift.** The key is a centroid of hidden states from one base and one
  corpus. Later overlays, other experts or continued base training move the
  hidden distribution, so the key silently stops describing the expert's
  traffic. `matches_base` only binds the family hash; nothing yet detects
  drift at load time. The fingerprint excludes the key's provenance by
  design, so drift must be detected by comparing keys, not hashes.
- **Expert interference.** The top-k budget is fixed: a new expert takes
  slots from existing ones, renormalisation shifts their weights, and two
  experts trained on overlapping corpora can both attract the same tokens.
  There is no capacity factor in `CpuMoELayer`; merges of many experts
  compound this and must be gated one at a time.
- **Checkpoint format versioning.** `FRTRAIN1` is at version 6
  (`CHECKPOINT_VERSION` in `src/training/export.rs`), `BlockMoeResConfig`
  evolves by optional serde fields, and `moe.router`'s documented shape
  `[num_experts, hidden_dim]` disagrees with `CpuMoE`'s `[hidden, num_experts]`
  consumption. Growing `num_experts` changes tensor shapes, which old loaders
  cannot infer; a merge must bump the checkpoint version or record the expert
  count explicitly. `ferrisres.expert.v1` itself needs a migration rule
  before v2: unknown fields are currently rejected by serde, so readers must
  be prepared to version-gate rather than silently ignore.
