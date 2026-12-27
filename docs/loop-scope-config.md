# Loop scope config: which layers loop, and how

Status: **design.** Feeds on `papers_research/layer_loop_research.md` and
implements R5 of `docs/looped-model-recipes.md`. Today the loop is one global
`visits: usize` over the whole stored stack; this document specifies the config
that lets a subset of layers loop, with per-group control of *how*.

## 1. The problem

`CpuBlockAttnResModel` carries `visits: usize` and every visit re-runs the
entire layer stack. The research (and the public looped-MoE recipe behind R5)
says the useful shape is **once at the ends, looped in the middle**: the
embedding-adjacent block does token-identity work, the head-adjacent block does
output-head work, and the middle blocks are the redundant ones. A single integer
cannot express that, and it forces per-visit machinery (KV slots, step
embedding, exit logic) onto layers that never revisit.

## 2. The config

A checkpoint gains an optional list of **loop groups**. Each group names a
contiguous, non-overlapping range of stored layers and how that range loops:

```toml
[model.loop]
# Desugars to today's behaviour when absent (whole stack, `visits`).
groups = [
  { layers = 0..2,  visits = 1 },
  { layers = 2..6,  visits = 3,
    kv_sharing = "first_visit_shared",   # per_visit | first_visit_shared
    local_window = 0,
    step_embedding = true },             # learned per-visit bias, trained
  { layers = 6..8,  visits = 1 },
]
```

Rules:

- **Ranges are contiguous and non-overlapping.** Every stored layer belongs to
  exactly one group; a layer not named runs once. A group with `visits = 1` is
  legal and is how "ends once" is written explicitly.
- **`visits` (the old field) is kept for compatibility.** A checkpoint with no
  `groups` desugars to one group covering all layers with `visits`. A
  checkpoint with both must agree or load is refused.
- **Per-group knobs are only the ones with evidence behind them:** visit count,
  KV sharing mode + local window (the shared-memory paper, arXiv:2610.02383),
  and a step embedding (Universal Transformers). Submodule sharing (SAV-style)
  and per-token routing (MoR-style) are *not* in this revision; the format must
  not preclude them, so groups stay a flat list that a future revision can
  extend.
- **Halting stays model-level.** `HaltingConfig` already exists; a group may
  declare `exit = true` to mark it as the group whose convergence the halting
  head reads. At most one group per checkpoint.

## 3. Code changes

| place | change |
|---|---|
| `src/model/checkpoint.rs` | `BlockMoeResConfig` gains `loop_groups: Vec<LoopGroup>` (serde default empty); validation: ranges contiguous, non-overlapping, within `num_layers`, ≤1 `exit` group |
| `src/model/cpu_block_attn_res.rs` | forward computes a per-layer visit count from the groups; KV slot count becomes `Σ_layers slots(layer)` instead of `layers × visits`; `PerVisit`/`FirstVisitShared` semantics unchanged per looping layer |
| `src/training/*` | `--visits N` keeps working (whole-stack desugar); new `--loop-groups '2..6:3,+2..6:shared'`-style flag (exact syntax at implementation) writes the groups into the checkpoint |
| `ferrisres convert` | new `--loop-range START..END --visits N` writes a single middle group instead of the global `visits`; `--visits 1` round trip is unchanged |
| `ferrisres infer` | reads groups; a checkpoint whose groups the backend cannot run is refused by name, as today |

## 4. Acceptance tests

Each row is a test, not a claim. The repo's rule applies: a recipe that cannot
move its number is not adopted.

| test | asserts |
|---|---|
| `loop_groups_desugar_matches_global_visits` | a checkpoint with no groups and `visits = 2` produces **bit-identical** logits to today on a fixed seed — the default changes nothing |
| `loop_groups_slot_count` | `Σ_layers slots(layer)` equals the hand-computed count for the example config (looped layers × per-group mode), asserted on the cache, not timing |
| `loop_groups_overlap_refused` | overlapping or gapped-beyond-once ranges are refused at load with a named error |
| `loop_groups_round_trip` | groups survive `FRTRAIN1` save/load and GGUF export with identical greedy output |
| `convert_loop_range_round_trip` | `convert --loop-range 2..6 --visits 2` on the synthetic fixture yields a checkpoint whose first/last layers run once (slot count and greedy-output checks) |
| **R5 acceptance (training)** | at equal tokens, middle-only looping holds validation loss vs whole-stack looping on the 111M smoke run; the delta is recorded. Loss without a number is not a result |

## 5. What this does not do

- It does not make `visits > 1` free: compute still scales with the looped
  group's visits, and a model not trained looped still degrades (see
  `docs/loop-conversion.md` limitations).
- It does not implement the loop gate (R1) or adaptive halting beyond marking
  the exit group; those ride on top of this config later.
- It does not change the ternary export story; group metadata is config, not
  weights, and the exported artefact must carry it or refuse looped checkpoints
  exactly as today.

## 6. Order

1. Config + validation + desugar test (no behaviour change).
2. Forward-pass slot accounting and the slot-count test.
3. `convert --loop-range` and the round-trip test.
4. Trainer flag + the R5 loss experiment on the 111M smoke run.