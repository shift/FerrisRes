# Procedure dataset v8: held-out workflow removal

The routing gate holds out ten workflows and tests them. Version 7 of
`sectionme/ferrisres-agentic-procedure` still contained 79 rows that named one
of those workflows, so it is training leakage. Version 8 removes them.

**Do not use v6 or v7 for the 45h campaign.** Both contain the leakage.

## What was removed

| Held-out id | `Feature:` name | Rows removed |
|---|---|---:|
| `recordings_gc` | Recordings Garbage Collection | 1 |
| `organise_files` | Organise files | 19 |
| `conflict_resolution` | Resolve A Conflicted Rebase | 19 |
| `testing` | Testing Workflow | 16 |
| `stale_build_artifact` | Diagnose A Stale Build Artifact | 1 |
| `web_research` | Web research | 1 |
| `sleep_cycle` | Sleep Cycle | 1 |
| `adversarial_review` | Adversarial Review | 19 |
| `release_gate` | Release Gate | 1 |
| `staged_handoff` | Staged work item workflow | 1 |
| **total** | | **79** |

The removed rows are the ten `Write a workflow: <Feature> — <Description>`
routing rows (prompt names the workflow, answer is its id) and 69 `Queue`,
`Delegate` or `Start` rows whose prompt or `delegate_workflow` arguments name
a held-out id. The table's dense rows are `organise_files`,
`conflict_resolution`, `adversarial_review` (19 each) and `testing` (16).
There are six single-row workflows, not seven; 19 + 19 + 19 + 16 + 6 = 79.

New row count: **2,289** (2,368 − 79).

## Ambiguous rows kept

No ambiguous held-out reference was kept. The detector exempts a bare ordinary
word unless it appears next to a workflow noun or workflow argument. In
practice:

- 17 rows containing `research` are kept because they refer to the shipped
  `research` / `Research Workflow`, which is not held out. The held-out id is
  `web_research` and its feature is `Web research`.
- Rows containing `release date`, `sleep tight` or `a conflict at that time`
  are ordinary English, not `Release Gate`, `Sleep Cycle` or
  `conflict_resolution`, and are kept.
- No row containing `testing` was kept: every occurrence in v7 was a workflow
  context, not a verb.

## Files

- `scripts/agentic_corpus/build_procedure_v8.py` — deterministic removal and
  validation.
- `scripts/agentic_corpus/held_out_workflows.json` — id, `Feature:` and
  `Description:` for the ten held-out workflows, copied from the gate's
  `held-out.json` and `examples/workflows/<id>.workflow`.
- `scripts/agentic_corpus/test_no_heldout_reference.py` — fails on a held-out
  feature name, id-as-answer, workflow-context id or full description.

## Reproduce and check

```bash
python3 scripts/agentic_corpus/build_procedure_v8.py \
    --v7 .work/v8/agentic_procedure-v7.jsonl \
    --held-out-info scripts/agentic_corpus/held_out_workflows.json \
    --out .work/v8/agentic_procedure.jsonl

python3 -m unittest scripts/agentic_corpus/test_no_heldout_reference.py -v
```

The build re-checks the v7 invariants on v8: one `<system>`, `<user>` and
`<step>` per row; one speaker line in system and user; no speaker in plan or
step; frozen tags only; self-ware banned strings absent; every retained row
byte-identical; no duplicate introduced. The shipped v6 file already repeated
104 rows, all of which remain inherited; the transform adds none.
