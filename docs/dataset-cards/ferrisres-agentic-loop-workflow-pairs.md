# Dataset card — `sectionme/ferrisres-agentic-loop-workflow-pairs`

Card version 1, 2026-12-12. Describes **version 2** of the dataset
(`currentVersionNumber: 2`, created 2026-12-11T23:17:29Z, 108 rows).

## Identity

| field | value |
|---|---|
| Kaggle id | `sectionme/ferrisres-agentic-loop-workflow-pairs` |
| title | FerrisRes agentic-loop workflow pairs |
| visibility | private |
| version described | **2**, 108 rows |
| file | `workflow_pairs.train.jsonl`, 409,823 bytes |
| file sha256 | `9af1f0044e58de777fdff67875db9d128200f556ac6e51f10f0e7dc78ab772d0` |
| rows | 108 |
| characters | 397,651 |
| packed tokens | **98,304** (24 windows of 4,096) |
| format | one JSON object per line, `{"text": "<rendered agentic template>"}` |

Token count was measured with `ferrisres corpus build` and
`frs-tokenizer-32k` 0.2.0, seq 4,096, no cross-document windows. As a
cross-check, `docs/corpus-45h.md` records 114,688 tokens for the 128-row
version; 114,688 − 98,304 = 16,384 = four windows, matching 20 removed rows.

## Composition

| rows | contents |
|---:|---|
| 54 | routing rows: task → workflow name |
| 54 | full-workflow rows: task → full `.workflow` body |
| **108** | total |

The 128-row source was 64 workflows × 2 rows. Version 2 removes the **10
held-out workflows** from `evals/orchestrator/held-out.json`, which is 10 × 2 =
20 rows, leaving 108. The version note also records these changes:

- a 14-row / 38-addition workflow tool audit patch;
- `delegate_workflow` replaced by `delegate_task`;
- `workflow_list` removed.

The previous 128-row version remains available as the rollback (version 1).

## Source and provenance

- 64 shipped `.workflow` files from the agentic-loop repository, branch
  `int/latest-2026-11-26`, commit `416ab120` per `docs/orchestrator-model.md`.
- Rendered by `scripts/agentic_corpus/render_workflow_pairs.py`, which reproduces
  the Rust `derive_task` and `ChatTemplate::Agentic` span order.
- AGPL-3.0-or-later. The Kaggle licence field is
  `Other (specified in description)`; the description names
  AGPL-3.0-or-later.

## Exclusions

The 10 held-out workflows are excluded from the training rows: `recordings_gc`,
`organise_files`, `conflict_resolution`, `testing`, `stale_build_artifact`,
`web_research`, `sleep_cycle`, `adversarial_review`, `release_gate`,
`staged_handoff`.

Substring checks after exclusion: `testing` still appears in 3 rows,
`web_research` in 1 and `adversarial_review` in 1. These are incidental
mentions (tool lists, example commands, prose), not held-out workflow rows; no
held-out workflow is a routing target. A strict benchmark should still treat the
file as contaminated by name and rely on the gate's 150 cases instead.

## Known defects

1. **No identity lines.** Version 2 rows begin at `<plan>` and contain no
   `<system>` block. The v2 agentic template requires an identity line as the
   first line of the system and user turns, and version 6 of the procedure
   dataset applies it. This file predates that transform.
2. **Superseded.** `docs/45h-campaign-status.md` calls this dataset
   "superseded". The training kernel prefers `agentic_procedure.jsonl` when it
   finds one; this file is the fallback.
3. **Workflow authoring only.** Every row is a routing decision or a full
   `.workflow` body. There are no tool-call, chat or refusal rows; those come
   from the procedure dataset and the templates.
4. **Held-out names remain as substrings**, as noted above.
5. **No teacher traces.** This is a deterministic render of shipped workflows;
   it carries no model-generated content and therefore no teacher licence
   question, but also no verified free-form behaviour.
6. **Packing drops partial windows.** 24 windows of 4,096 are usable by the
   trainer; the file is not a token-for-token record of 108 independent rows.

## Provenance

- Kaggle API `datasets view` and `datasets list` responses for version 2, read
  2026-12-12.
- Row, character, tag and target counts: direct scan of the downloaded
  `workflow_pairs.train.jsonl`, 2026-12-12.
- Token count: `ferrisres corpus build` with the 0.2.0 tokenizer, 2026-12-12.
- `evals/orchestrator/held-out.json` (branch `eval/gate-v2`) for the exclusion
  list.
- `scripts/agentic_corpus/render_workflow_pairs.py`.
