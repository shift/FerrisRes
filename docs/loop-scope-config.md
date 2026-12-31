# Loop scope config: which layers loop, and how

Status: **implemented for inference and training** (config, validation, desugar,
slot accounting, `convert --loop-range`, `train --loop-range`, `train
--loop-schedule`, checkpoint + GGUF round trips, and a trainer forward/backward
that learns grouped scopes). The one open item is the definitive R5 **loss
number** on the 111M smoke run. CPU-scale proxies have been run (16M params, 25k
tokens, seed 42): R5 middle-only looping holds vs whole-stack (6.98 vs 7.03,
no-loop 6.90); R6 per-visit contracting schedule beats static middle-only (6.995
vs 7.017, whole-stack 7.123). Both proxy arms were still descending at the cut,
so the 111M run remains the acceptance test. Feeds on
`papers_research/layer_loop_research.md` and implements R5 of
`docs/looped-model-recipes.md`. Before this change the loop was one global
`visits: usize` over the whole stored stack; this document specifies the config
that lets a subset of layers loop, with per-group control of *how*.

The TOML sketch below is the *conceptual* shape only. The implemented surface
is the JSON `loop_groups` field on `BlockMoeResConfig` (serde-default empty),
whose per-group fields are **`start`** (inclusive), **`end`** (exclusive),
**`visits`**, plus the optional **`step_embedding`** (parsed, but a group that
sets it is refused at load by name — not yet implemented) and **`exit`** (the
halting group, at most one). The CLI surface is `ferrisres convert
--loop-range START..END`, `ferrisres train --loop-range START..END`, and
`ferrisres train --loop-schedule START..END[@VISITS],...` (per-visit schedule,
see §2.1). GGUF carries the groups as the `ferrisres.loop_groups` metadata key
(flat u64 triples: start, end, visits). GPU **training** honours a grouped
scope (`train --loop-range` with `--device gpu`): the forward/backward skip
layers whose budget is exhausted at a visit, and per-step visit sampling scales
the budgets so the scope's shape survives. GPU **inference** (`forward_gpu`)
still refuses a non-uniform scope by name, because it runs a uniform visit
count.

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
# CONCEPTUAL ONLY — see the note above for the implemented JSON field names.
[model.loop]
# Desugars to today's behaviour when absent (whole stack, `visits`).
groups = [
  { start = 0, end = 2, visits = 1 },
  { start = 2, end = 6, visits = 3 },
  { start = 6, end = 8, visits = 1 },
]
```

The implemented JSON shape (what a checkpoint / GGUF actually carries) is:

```json
{
  "loop_groups": [
    { "start": 0, "end": 2, "visits": 1 },
    { "start": 2, "end": 6, "visits": 3 },
    { "start": 6, "end": 8, "visits": 1 }
  ]
}
```

### 2.1 Per-visit schedule (`--loop-schedule`)

A static group gives every layer in the range the same visit count on every
iteration. U-Loop (arXiv 2612.41726) instead contracts/expands the recurrent
span across iterations. `ferrisres train --loop-schedule` expresses that:
comma-separated `START..END[@VISITS]` segments, where a segment without
`@VISITS` runs `--visits` times. Adjacent segments with different counts give
the looped span a schedule. Example — layers 2–3 loop three times, layers 4–5
twice (a contracting schedule):

```
ferrisres train --loop-schedule 2..4@3,4..6@2 --visits 3 ...
```

This desugars to the same `loop_groups` config (one group per segment), so it
is stored in the checkpoint and round-trips through GGUF exactly like
`--loop-range`. It is mutually exclusive with `--loop-range`. CPU-scale proxy
result (16M params, 25k tokens, seed 42, visits 3): contracting schedule
**6.995** ≤ static middle-only **7.017** ≤ whole-stack **7.123** — see
`artifacts/r6-cpu-proxy/`.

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

| place | change | state |
|---|---|---|
| `src/model/checkpoint.rs` | `BlockMoeResConfig` gains `loop_groups: Vec<LoopGroup>` (serde default empty); validation: ranges contiguous, non-overlapping, within `num_layers`, ≤1 `exit` group | done |
| `src/model/cpu_block_attn_res.rs` | forward computes a per-layer visit count from the groups; KV slot count becomes `Σ_layers slots(layer)` instead of `layers × visits`; `PerVisit`/`FirstVisitShared` semantics unchanged per looping layer; `forward_gpu` refuses non-uniform scopes by name | done |
| `src/training/*` | `--visits N` keeps working (whole-stack desugar); `F32Model` carries `loop_groups`, its forward skips per-layer visits and its backward reads `visit`/`layer` off the cache entry; `write_converted_checkpoint_with_loop_range` writes one group; halting + grouped scopes is refused by name | done |
| `ferrisres train` | new `--loop-range START..END` trains only that range `--visits` times (layers outside run once); the scope is stored in the checkpoint and a resume with a different scope is refused by name; `--device gpu` honours it (forward/backward skip exhausted layers; visit sampling scales budgets) | done |
| `ferrisres train` | new `--loop-schedule START..END[@VISITS],...` gives each segment of the looped span its own visit count (U-Loop style, arXiv 2612.41726); desugars to the same `loop_groups` config, mutually exclusive with `--loop-range`, resume with a differing schedule refused by name | done |
| `ferrisres convert` | new `--loop-range START..END` writes a single middle group instead of the global `visits`; `--visits 1` round trip is unchanged | done |
| `ferrisres infer` | reads groups; a checkpoint whose groups the backend cannot run is refused by name, as today | done |
| `src/training/train_loop.rs` / `src/training/export.rs` / `src/training/export_gguf.rs` | checkpoint format version 10 carries the groups; GGUF carries them as `ferrisres.loop_groups` u64 triples | done |

## 4. Acceptance tests

Each row is a test, not a claim. The repo's rule applies: a recipe that cannot
move its number is not adopted.

| test | asserts | state |
|---|---|---|
| `loop_groups_desugar_matches_global_visits` | a checkpoint with no groups and `visits = 2` produces **bit-identical** logits to today on a fixed seed — the default changes nothing | done |
| `loop_groups_slot_count` | `Σ_layers slots(layer)` equals the hand-computed count for the example config (looped layers × per-group mode), asserted on the cache, not timing | done |
| `loop_groups_validation_refuses_bad_scopes` | overlapping, out-of-bounds, empty, and inverted ranges are refused at load with a named error | done |
| `loop_groups_change_logits_where_layers_loop` | grouped scopes change logits exactly where the groups differ from whole-stack looping | done |
| `checkpoint_round_trip_preserves_loop_groups` | groups survive `FRTRAIN1` save/load; version is 10 with groups, unchanged without | done |
| `convert_gguf_round_trip_preserves_loop_groups` | groups survive GGUF export + reload with the same per-layer budgets | done |
| `convert_loop_range_round_trip` | `convert --loop-range 2..6 --visits 2` on the synthetic fixture yields a checkpoint whose first/last layers run once (slot count and greedy-output checks); out-of-bounds ranges are refused | done |
| `gradient_check_with_loop_groups` | the analytic gradient of a grouped-scope forward matches a central finite difference on every tensor (eps 1e-3, the grouped curvature amplifies FD truncation error at 1e-2) | done |
| `uniform_loop_group_matches_rectangular_gradients` | a single group covering the whole stack produces gradients **bit-identical** to the rectangular `visits` path — the desugar changes no number | done |
| `f32_forward_matches_cpu_with_loop_groups` | the trainer's grouped forward matches `CpuBlockAttnResModel`'s logits to 1e-4 | done |
| `halting_with_loop_groups_is_refused` | combining halting with grouped scopes panics by name (halting backward reads a rectangular cache) | done |
| `trainer_learns_with_loop_groups` | 30 Adam steps on a grouped scope drop the loss by more than 0.05 | done |
| `train_loop_with_loop_range_reduces_loss_and_stores_scope` | the CLI path trains a grouped scope (loss falls), a same-scope resume continues, and a different-scope resume is refused by name | done |
| **R5 acceptance (training)** | at equal tokens, middle-only looping holds loss vs whole-stack looping. CPU-scale proxy (16M params, 25k tokens, 3 arms, seed 42): middle-only **6.98** ≤ whole-stack **7.03**, no-loop **6.90**; the looped arms were still descending at the cut, so the 111M smoke run stays the definitive number. Loss without a number is not a result | CPU proxy done; 111M open |
| **R6 acceptance (training)** | a per-visit contracting schedule holds or beats a static middle-only group at equal tokens. CPU-scale proxy (16M params, 25k tokens, seed 42, visits 3): contracting **6.995** ≤ static middle-only **7.017** ≤ whole-stack **7.123** (`artifacts/r6-cpu-proxy/`); the 111M smoke run stays the definitive number | CPU proxy done; 111M open |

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

1. Config + validation + desugar test (no behaviour change). — done
2. Forward-pass slot accounting and the slot-count test. — done
3. `convert --loop-range` and the round-trip test. — done
4. Trainer flag (`train --loop-range`) + grouped forward/backward + the
   gradient/parity/learning tests. — done
5. The R5 loss experiment (middle-only vs whole-stack at equal tokens). — CPU
   proxy done (16M params, 25k tokens: middle-only 6.98 vs whole-stack 7.03);
   the 111M smoke run is still open
6. The R6 per-visit schedule (`--loop-schedule`, U-Loop style). — implemented
   and CPU proxy done (contracting 6.995 ≤ static 7.017 ≤ whole-stack 7.123);
   the 111M smoke run is still open