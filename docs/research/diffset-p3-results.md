# Diffset P3 — case-based retrieval baseline + Row B determination

**Status: record written after the P3 work; the frozen pre-registration
(`diffset-acceptance.md`) is untouched.**

## Row B determination: **BLOCKED**

Frozen criterion #9 requires a **real held-out failure cluster with a
deterministic repro** that a previously verified edit episode turns red→green.
Per the task's honesty rule, episodes are never fabricated.

Search performed (no qualifying artefact found):

- **Repo**: no recorded episodes; no CAS objects carrying a populated
  `failure_signature`; the `src/corpus/testdata/*.json` files are unit-test
  fixtures, not failure logs.
- **Dev box home**: `~/Downloads/reproduce-build-249455345.sh` is a
  Hydra-generated *build* repro, not a model-behaviour failure.
- **gw** (`shift@192.168.1.148`): only `reproducibility.md` docs and an
  `improve_from_failures.workflow` flow *definition* — no recorded failure
  episodes with repros.
- **Research docs**: the "repro" mentions are build/run plans, a GPU numerical
  divergence (infrastructure, not a weight-editable model failure), and paper
  notes.

Conclusion: no real failure cluster exists that a sparse-delta weight edit
could legitimately fix, so **Row B is reported BLOCKED**, not approximated and
not fabricated. Row A (numerics) plus the infrastructure are delivered.

## Retrieval baseline (infrastructure, delivered)

`src/edit/retrieval.rs` implements the case-based repair-reuse retrieval
baseline over the append-only ledger. Local only; no external egress.

- **Semantic ranking** — `retrieve` / `retrieve_in`: Jaccard similarity over
  lowercase-alphanumeric tokens of an episode's `failure_signature` +
  candidate `targets`. Ranks the closest episodes first.
- **Time split** — `time_split`: the ledger is append-only, so index order is
  recording order. The earliest `corpus_n` episodes form the retrieval corpus;
  the rest are held out. A query whose only match is a *later* episode
  retrieves nothing from the corpus (no future leakage) — asserted by test.
- **Random control** — `random_control`: a seeded (splitmix64), semantics-free
  ablation that selects episodes in pseudo-random order. It is the
  "random-coordinate / random-layer" control and must sit at chance.

CLI: `ferrisres edit retrieve-similar --query <sig> [--k N] [--status S]
[--ledger DIR]` prints ranked hits with scores.

## Measurements

| item | value | tag |
|------|-------|-----|
| `cargo test --release --lib` | 2205 passed, 0 failed, 14 ignored | [M] |
| retrieval unit tests | 6 passed (Jaccard, ranking, control determinism, control-at-chance, time-split prefix, no-leakage) | [M] |
| control-at-chance band | 30–80 of 200 seeds pick the correct episode (chance = 50) | [M] |
| CLI demo `retrieve-similar` | "tokenizer mismatch with BPE" → tokenizer episode (0.2727); "quantization overflow" → quantization episode (0.2000); "completely unrelated zzz" → no match | [M] |

The control-at-chance test is the key negative-result check: over 200 seeds the
semantics-free control picks the correct episode ~1/4 of the time (chance),
while semantic retrieval is exact. This demonstrates that the *semantic
structure*, not mere retrieval, is what makes case-based reuse work.

## What this does NOT claim

- No capability row. Retrieval is exercised against **fixture** episodes only;
  fixtures are excluded from verified counts.
- No red→green repair is claimed (Row B BLOCKED above).
- The "fixes the failure" oracle step (apply the retrieved edit, confirm the
  failure clears) cannot be run without a real failure; it remains
  infrastructure-ready but unexercised against real data.