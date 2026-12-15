# Workflow tool-list audit

**Scope.** 128 dataset rows from
`sectionme/ferrisres-agentic-loop-workflow-pairs` were read. They are 64
workflows, each with a routing row (`workflow: <id>`) and a full `@workflow`
row. Only the 64 full rows carry a `Tools:` list and step text; the routing
rows supply the workflow ids. The analyser is
[`audit_tools.py`](audit_tools.py), its result is
[`workflow-tool-audit.json`](workflow-tool-audit.json), and the proposed
corrections are in [`training-patch.jsonl`](training-patch.jsonl).

**Inputs were read-only.** The dataset at
`/home/shift/.local/share/opencode/worktree/cd1838/gate-cases/.gate-work/workflow_pairs.jsonl`
has SHA-256 `8fb517a9…` and was not modified. `gate-v1.jsonl` still has SHA-256
`283dbbcf3387966d40300f9a29b80250ab52df5380c4da25f751a7da6ddb416f`,
the frozen hash. No gate case was edited.

**Verdict in one paragraph.** `routing-045` was a real defect, and it was not
unique, but the *action-tool* form of it was rare. Thirty-eight explicit tool
omissions occurred in fourteen workflows. Three were action tools: `chat`
called `db_search` and `knowledge_query` without granting them, and
`release_gate` called `memory_query` in its `verdict` state without granting
it. The other thirty-five were terminal `done`/`failed` omissions in thirteen
workflows. The patch adds all 38 grants. It also replaces the invented
`delegate_workflow` with the registered `delegate_task` and removes the
invented `workflow_list` from `chat`. The re-audit of the patched rows reports
**0 contradictory, 52 ambiguous, 12 benign**, and all 50 held-out routing cases
are sound. `routing-036` was sound before and after; the validator's premise
about it is not supported by the row.

## What was checked

For each full workflow row the analyser records:

1. the union of the declared `Tools:` entries, with each state's list kept in
   `state_findings`;
2. every exact tool name that appears in the step text, and every verb phrase
   that names a mechanism ("run the tests", "read the file", "write a report");
3. the four mismatch classes:
   - **(a)** an explicit tool name used in a step but absent from that state's
     `Tools:` list. The analyser separates *action* tools from the terminal
     `done`/`failed` controls.
   - **(b)** a `Tools:` entry never referenced anywhere in the workflow (a
     union over states, so a state may legitimately grant a tool it does not
     call).
   - **(c)** a state whose step text names no mechanism at all, which makes the
     step untestable for routing.
   - **(d)** a declared tool that is not in `allowlist.txt`.

Only `When:` and `Description:` lines drive verb inference; `Then:` lines are
result and transition statements, and a name on a `Then:` line is still caught
by the exact-name path. Negated mentions ("never call `memory_store`"), JSON
argument values (`"tool": "file_edit"`), comments and prior-result mentions
("the commit `git_commit` returned") are not treated as calls.

The severity scale is deliberately tied to routing:

| severity | meaning |
|---|---|
| `contradictory` | an **action** tool is called but not granted, or a `Tools:` entry is an invented name (neither allowlisted, nor a documented registry gap, nor a dynamic MCP name). The row cannot be routed as written. |
| `ambiguous` | a terminal `done`/`failed` call is not granted; a verb phrase implies a missing mechanism; a non-terminal state names no mechanism; a documented registry gap is declared; or a non-blanket unused grant exists. The row is underspecified or teaches a tool the default registry cannot return. |
| `benign` | only blanket `skill_read`/`skill_search` grants or terminal-state bookkeeping. |

The full state-level evidence, including the declared and called sets per state,
is in `workflow-tool-audit.json`.

## Totals

### By severity

| severity | before patch | after patch |
|---|---:|---:|
| `contradictory` | 2 | **0** |
| `ambiguous` | 53 | 52 |
| `benign` | 9 | 12 |
| **total** | **64** | **64** |

Before the patch the two contradictory rows were `chat` and `release_gate`.
After the 38 additions and the two tool-name fixes neither remains
contradictory: `release_gate` is benign, and `chat` is ambiguous only for the
documented `web_search` registry gap. The twelve benign rows after the patch
are `dependency_bump`, `eval_sweep`, `heartbeat`, `model_downshift`,
`orchestrator`, `record_baselines`, `recordings_gc`, `release_gate`,
`requirements`, `sleep_cycle`, `stuck_job_reaper` and `verifier_lane`.

### By class

| class | after patch | workflows | split |
|---|---:|---:|---|
| **a** exact omission | 0 (38 before) | 0 (14 before) | was 3 action, 35 terminal |
| **a** verb-inferred omission | 16 | 12 | — |
| **b** declared but never referenced | 331 (332 before) | 64 | 124 blanket, 50 terminal, 157 other |
| **c** state names no mechanism | 116 states | 58 | 37 untestable, 79 terminal |
| **d** declared tool not in allowlist | 14 (16 before) | 13 | 12 documented gaps, 2 dynamic MCP; 0 invented |

Class (b) affects every workflow because `skill_read` and `skill_search` are
granted in nearly every state and referenced in almost none. Excluding those
two blanket grants and the terminal controls leaves 157 genuinely broad or
stale grants, across workflows such as `diagnose` (13),
`improve-architecture` (12), `prototype` (10), `development` (9) and
`worktree_fix` (8). The one grant removed by the patch is `workflow_list`.

The non-allowlisted declarations are:

| tool | kind | workflows |
|---|---|---|
| `file_write` | documented registry gap | `adversarial_review`, `conflict_resolution`, `eval_gate`, `refactor_split`, `stale_build_artifact` |
| `web_search` | documented registry gap | `chat`, `child_chat`, `web_research` |
| `session_notebook` | documented registry gap | `assistant`, `diagnose`, `task_review`, `worktree_fix` |
| `mcp__tickets__close`, `mcp__tickets__list_open` | dynamic MCP | `ticket_queue` |

The three documented gaps are the names the gate README already records as
shipped in workflows but absent from the default run registry. They are still a
training defect: a row that grants `file_write` teaches a tool the default
router cannot call. They are classified `ambiguous` rather than
`contradictory` because the mismatch is known and is not the routing action of
the states that carry them. Before the patch, `delegate_workflow` and
`workflow_list` were also declared in `chat` and were classified `invented`.
The patch removes both: `delegate_workflow` becomes the registered
`delegate_task`, and the `workflow_list` grant and its calling clause are
removed.

## The 10 worst rows

**This ranking is the pre-patch audit.** It is kept as the record of what the
audit found and why each row was ranked. `chat` and `release_gate` were the two
contradictory rows then; both are clean after the patch (see
[After the patch](#after-the-patch-final)).

Ranked by a fixed weight that puts action-tool omissions first, then invented
names, then terminal omissions, then inferred and mechanism-less findings and
unused grants. Ties are broken by workflow id. The exact offending text is
quoted; the full per-state data is in the JSON.

### 1. `chat` — contradictory

- class a exact: 2; class a inferred: 0; class b non-blanket: 4; class c untestable: 0; class d: 3.
- exact omissions:
  - `answer` omits `db_search` (action): "When: Use memory_search or db_search only when the answer may already be known"
  - `answer` omits `knowledge_query` (action): "When: Use knowledge_query for questions about this repository's code, symbols, or structure; the index is the first stop, not file_read"
- declared but never referenced: `delegate_task`, `file_grep`, `file_ls`, `project_info`.
- unknown declarations: `delegate_workflow` (invented), `web_search` (documented_registry_gap), `workflow_list` (invented).

### 2. `release_gate` — contradictory

- class a exact: 2; class a inferred: 0; class b non-blanket: 0; class c untestable: 0; class d: 0.
- exact omissions:
  - `failed_gate` omits `failed` (terminal): "Then: Call failed with a verdict that is explicitly not green and names the commit"
  - `verdict` omits `memory_query` (action): "When: Call memory_query with entity_type "release_gate" and filters {"commit": "<commit>"} and limit 100 to read the ledger rows for this commit; ignore every row whose `commit` is not the commit under test"

### 3. `inbox_triage` — ambiguous

- class a exact: 6; class a inferred: 1; class b non-blanket: 0; class c untestable: 0; class d: 0.
- exact omissions:
  - `scan` omits `done` (terminal): "Then: Call done with the work list, every skip with its reason, and whether the manifest existed"
  - `extract` omits `done` (terminal): "Then: Call done with one result per work item: slug, source path, sha256, status `extracted` or `extraction_failed`"
  - `classify` omits `done` (terminal): "Then: Call done with the full classification and the confidence of every field"
  - `file` omits `done` (terminal): "Then: Call done with every filed path, its topic, and every suffix applied"
  - `obligations` omits `done` (terminal): "Then: Call done with every task id, its item, its due date or `unset`, and its relationship"
  - `draft` omits `done` (terminal): "Then: Call done with every draft path and whether it is a draft or a note"
- verb-inferred omissions:
  - `extract`: "record status" implies one of ['memory_store'].

### 4. `conflict_resolution` — ambiguous

- class a exact: 3; class a inferred: 0; class b non-blanket: 3; class c untestable: 1; class d: 1.
- exact omissions:
  - `preflight` omits `failed` (terminal): "Then: Call failed naming the missing precondition"
  - `inspect` omits `failed` (terminal): "Then: If the rebase aborted for a reason other than a conflict, call failed with that reason"
  - `verify` omits `failed` (terminal): "Then: Call failed with the first error and the command when the check fails"
- mechanism-less states:
  - `resolve`: "When: For an additive conflict, keep both sides as complete units, in the order the file already uses"
- declared but never referenced: `file_edit`, `file_read`, `file_write`.
- unknown declarations: `file_write` (documented_registry_gap).

### 5. `eval_gate` — ambiguous

- class a exact: 3; class a inferred: 0; class b non-blanket: 2; class c untestable: 1; class d: 1.
- exact omissions:
  - `select` omits `failed` (terminal): "Then: Call failed with `no metric declared for these paths` when the change touches a measured area but declares none"
  - `baseline` omits `failed` (terminal): "Then: Call failed when the baseline store cannot be read at all"
  - `run` omits `failed` (terminal): "Then: Call failed when a metric command cannot be started at all, naming the command"
- mechanism-less states:
  - `compare`: "When: Mark each metric `pass`, `regression`, `unmeasured`, `stale` or `unstable` by comparing to its floor first, then its delta allowance, then its minimum sample"
- declared but never referenced: `file_read`, `file_write`.
- unknown declarations: `file_write` (documented_registry_gap).

### 6. `stale_build_artifact` — ambiguous

- class a exact: 3; class a inferred: 0; class b non-blanket: 2; class c untestable: 0; class d: 1.
- exact omissions:
  - `reproduce` omits `failed` (terminal): "Then: Call failed when the command cannot be run at all"
  - `private_target` omits `failed` (terminal): "Then: Call failed with both logs when it does not: the bug is then in the source"
  - `real_bug` omits `failed` (terminal): "Then: Call failed naming the caller and the missing definition"
- declared but never referenced: `file_read`, `file_write`.
- unknown declarations: `file_write` (documented_registry_gap).

### 7. `refactor_split` — ambiguous

- class a exact: 3; class a inferred: 0; class b non-blanket: 1; class c untestable: 0; class d: 1.
- exact omissions:
  - `measure` omits `failed` (terminal): "Then: Call failed naming the branch that holds it"
  - `tests_first` omits `failed` (terminal): "Then: Call failed when the counts differ"
  - `split_impl` omits `failed` (terminal): "Then: Call failed naming the step that did not compile"
- declared but never referenced: `file_read`.
- unknown declarations: `file_write` (documented_registry_gap).

### 8. `build_placement` — ambiguous

- class a exact: 3; class a inferred: 0; class b non-blanket: 1; class c untestable: 0; class d: 0.
- exact omissions:
  - `advertise` omits `failed` (terminal): "Then: Call failed with `no-node-capable` when none remain"
  - `select` omits `failed` (terminal): "Then: Call failed with `node-above-ceiling` or `node-disk-low` when every candidate fails the floor"
  - `run` omits `failed` (terminal): "Then: Call failed when the release fails: a leaked lease is a node that will accept nothing else"
- declared but never referenced: `file_read`.

### 9. `mesh_two_node` — ambiguous

- class a exact: 3; class a inferred: 0; class b non-blanket: 1; class c untestable: 0; class d: 0.
- exact omissions:
  - `preflight` omits `failed` (terminal): "Then: Call failed with the missing precondition otherwise"
  - `assert` omits `failed` (terminal): "Then: Call failed naming the missing check when any of them is absent"
  - `diagnose` omits `done` (terminal): "Then: Call done with the classification and the evidence"
- declared but never referenced: `file_read`.

### 10. `development` — ambiguous

- class a exact: 0; class a inferred: 0; class b non-blanket: 9; class c untestable: 4; class d: 0.
- mechanism-less states:
  - `research`: "When: Researcher investigates:"
  - `plan`: "When: Deconstructor creates:"
  - `implement`: "When: Builder implements:"
  - `document`: "When: Architect updates:"
- declared but never referenced: `ast_edit`, `ast_node_read`, `ast_outline`, `ast_parse`, `ast_query`, `escalate`, `file_ls`, `file_read`, `memory_store`.

## Held-out routing verdict

The ten held-out workflows and their routing cases:

| held-out workflow | severity | a | a inf | b | c | d | routing cases |
|---|---|---:|---:|---:|---:|---:|---|
| `recordings_gc` | benign | 0 | 0 | 2 | 2 | 0 | routing-001 … routing-005 |
| `organise_files` | ambiguous | 0 | 0 | 4 | 1 | 0 | routing-006 … routing-010 |
| `conflict_resolution` | ambiguous | 0 | 0 | 5 | 3 | 1 | routing-011 … routing-015 |
| `testing` | ambiguous | 0 | 1 | 5 | 2 | 0 | routing-016 … routing-020 |
| `stale_build_artifact` | ambiguous | 0 | 0 | 4 | 2 | 1 | routing-021 … routing-025 |
| `web_research` | ambiguous | 0 | 0 | 4 | 1 | 1 | routing-026 … routing-030 |
| `sleep_cycle` | benign | 0 | 0 | 2 | 2 | 0 | routing-031 … routing-035 |
| `adversarial_review` | ambiguous | 0 | 0 | 3 | 3 | 1 | routing-036 … routing-040 |
| `release_gate` | `benign` | 0 | 0 | 2 | 1 | 0 | routing-041 … routing-045 |
| `staged_handoff` | ambiguous | 0 | 0 | 11 | 0 | 0 | routing-046 … routing-050 |

**All 50 routing cases are sound after the patch.** For each one, the accept set
is a subset of the `Tools:` list of the state the prompt targets. Eight cases
where the text-only best match differed from the accept-aware match were read
by hand; in each the accept-aware state is the plausible target (for example
`routing-005` targets `select`, not the neighbouring `prune`, because `select`
is the state that reads the baseline; `routing-019` targets `pending`, which
loads the test files, not `testing`). The audit table in the JSON records the
target state for every case.

**`routing-045` was invalidated by `release_gate` before the patch.** The case
asks:

> Read the ledger rows for this commit and find any gate that has no row.

`release_gate`'s `@state.verdict` says:

> When: Call memory_query with entity_type "release_gate" and filters
> {"commit": "<commit>"} and limit 100 to read the ledger rows for this commit;
> ignore every row whose `commit` is not the commit under test

and its `Tools:` list was `bash`, `memory_store`, `done`, `failed`, `skill_read`,
`skill_search`. `memory_query` was absent. The gate case is semantically right
about the step text but contradicted the workflow grant. The gate is frozen and
was not edited; the patch adds `memory_query` to that state's `Tools:` list, and
the re-audit reports the case sound.

**`release_gate` was the only contradictory held-out workflow, and it
invalidated only `routing-045`.** Its other four cases target `preflight` and
`gate_tests`, whose accept tools (`file_read`, `bash`, `memory_store`) are all
declared. `routing-041` … `routing-044` were and remain sound.

**`routing-036` is sound; the validator's premise does not reproduce.** The
case asks:

> Load the task, the full diff against the merge base and the changed files
> for the review.

`adversarial_review`'s `@state.gather` says "Call bash to read the task, the
full diff … and the changed files" and its `Tools:` list is `bash`, `file_read`,
`memory_get`, `evidence_query`, `skill_read`, `skill_search`. `bash` is
declared, as is `memory_get`. There is no `bash`-stated-but-only-`memory_get`-
listed defect here. The real omissions in that workflow are terminal: `gather`
and `attack` call `failed` without granting it, which makes the workflow
`ambiguous`, not the routing case invalid.

After the patch the remaining held-out workflows are `ambiguous` for reasons
that do not change any accept set: a documented registry gap (`file_write` in
`conflict_resolution`, `stale_build_artifact` and `adversarial_review`;
`web_search` in `web_research`), one verb-inferred omission in `testing`,
mechanism-less states, and broad unused grants in `staged_handoff`. The routing
cases for those workflows accept only allowlisted tools that the target state
declares. In particular `web_research` declares `web_search` but no routing
case accepts it; `routing-027` and `routing-029` accept `web_fetch`, which is
declared. `release_gate` is benign after the patch.

## Proposed training patch

[`training-patch.jsonl`](training-patch.jsonl) contains 14 rows and 38
additions. Every addition is a tool the state's step text explicitly calls with
an allowlisted name and the `Tools:` list omits. The patch does not change the
dataset; it emits `{id, row_index, changes, row}` and the operator versions the
dataset.

| workflow | state → tool |
|---|---|
| `adversarial_review` | `gather` → `failed`; `attack` → `failed` |
| `build_placement` | `advertise` → `failed`; `select` → `failed`; `run` → `failed` |
| `chat` | `answer` → `db_search`, `knowledge_query` |
| `conflict_resolution` | `preflight` → `failed`; `inspect` → `failed`; `verify` → `failed` |
| `dependency_bump` | `inspect` → `failed`; `rejected` → `failed` |
| `eval_gate` | `select` → `failed`; `baseline` → `failed`; `run` → `failed` |
| `inbox_triage` | `scan`, `extract`, `classify`, `file`, `obligations`, `draft` → `done` |
| `main_health` | `preflight` → `failed`; `broken` → `done` |
| `mesh_two_node` | `preflight` → `failed`; `assert` → `failed`; `diagnose` → `done` |
| `refactor_split` | `measure` → `failed`; `tests_first` → `failed`; `split_impl` → `failed` |
| `release_gate` | `failed_gate` → `failed`; `verdict` → `memory_query` |
| `stale_build_artifact` | `reproduce` → `failed`; `private_target` → `failed`; `real_bug` → `failed` |
| `verifier_lane` | `reclaim` → `failed`; `run` → `failed` |
| `verify_branches` | `preflight` → `failed`; `run` → `failed` |

**No removal is emitted.** A tool that is "unused" by the audit is
unreferenced by the step text, not proven unnecessary: the corpus often
expresses the same action as a verb phrase ("keep both sides", "read each
source") that a deterministic scanner cannot map without judgement. Deleting
such a grant would be a semantic edit, so the patch leaves the class (b) list
for the operator to review. The only deterministic fixes are additions. A
concrete example is `organise_files`: it declares `file_read` without an `apply`
step that calls it, yet `routing-009` accepts `file_read`; deleting the grant
would invalidate a held-out case.

The 38 additions alone did not fully clear `chat`: they added the two missing
allowlisted tools but left `delegate_workflow` and `workflow_list` (invented)
and `web_search` (documented gap) in place. Two additional tool-name fixes were
therefore applied to `chat` and are recorded in that row's `extra_fixes`:
`delegate_workflow` is replaced by the registered `delegate_task` in the
`Front door`, `Side effects`, `Then` and `Tools:` occurrences (the duplicate
grant is removed), and the `workflow_list` grant and its calling clause are
removed. The `When` clause now reads: "For work that is multi-step, slow or
outlives this turn, delegate to a named workflow (assistant, research,
web_research, document_summary for personal work); keep a simple question
answered inline; never guess a workflow name." The patch also clears the
`release_gate` contradiction, including `routing-045`'s missing `memory_query`.

## After the patch (final)

The re-audit of the patched 128 rows reports:

| severity | workflows |
|---|---:|
| `contradictory` | 0 |
| `ambiguous` | 52 |
| `benign` | 12 |

| class | occurrences |
|---|---:|
| **a** exact omission | 0 |
| **a** verb-inferred omission | 16 |
| **b** declared but never referenced | 331 |
| **c** state names no mechanism | 116 states |
| **d** declared tool not in allowlist | 14 |

`chat` is `ambiguous` only because it still declares the documented
`web_search` gap; `release_gate` is `benign`. All 50 held-out routing cases are
sound. The final 108-row training file excludes the ten held-out workflows.

The full result is [`workflow-tool-audit.json`](workflow-tool-audit.json).

## What was not verified

* **No model was run.** This is a static audit of text and tool lists. It is not
  a score, and it does not claim any routing case passes or fails against a
  model.
* **The allowlist provenance was taken as given.** It was not re-derived from
  the `vincents-ai/agentic-loop` source because that repository is not checked
  out here. `delegate_workflow` and `workflow_list` are absent from the frozen
  116-name allowlist, and no registration for either was found in the
  agentic-loop source; the MCP server exposes a `workflows` resource, not an
  orchestrator tool. If either name exists in a newer registry, the allowlist
  is stale rather than the row invented.
* **Verb-inferred findings are heuristic.** The 16 class (a) inferred findings
  and the 37 untestable class (c) states depend on the phrase table in
  `audit_tools.py`. Every exact-name finding was read by hand; the inferred
  ones are lower confidence and are marked `"confidence": "verb"`.
* **Class (b) is a workflow-union measure.** It does not say a grant is unused
  in every state; the per-state `declared`, `called` and `mentioned` sets in
  `state_findings` support that narrower reading if an operator wants it.
* **The routing target-state mapping is a heuristic aid.** The accept-aware
  target is the state that declares every accepted tool and is closest by IDF
  cosine to the prompt. The 50 cases were checked by hand; the target names are
  reported for traceability, not used to change the gate.
* **`routing-047` has a target ambiguity worth noting.** Its prompt says "check
  the working tree state before the implement stage starts editing". The audit's
  text match names `review`; `triage` and `implement` also declare `git_status`.
  The case is sound in all three, but the named state should be clarified when
  the gate is next revised.

## Reproduce

```bash
# Pre-patch audit of the 128-row source.
python3 evals/orchestrator/audit_tools.py \
  --dataset /home/shift/.local/share/opencode/worktree/cd1838/gate-cases/.gate-work/workflow_pairs.jsonl \
  --allowlist evals/orchestrator/allowlist.txt \
  --held-out evals/orchestrator/held-out.json \
  --gate evals/orchestrator/gate-v1.jsonl \
  --out .audit-work/workflow-tool-audit.before.json \
  --patch .audit-work/training-patch.before.jsonl

# Final re-audit of the patched rows. This is the committed result.
python3 evals/orchestrator/audit_tools.py \
  --dataset .audit-work/workflow_pairs.final.jsonl \
  --allowlist evals/orchestrator/allowlist.txt \
  --held-out evals/orchestrator/held-out.json \
  --gate evals/orchestrator/gate-v1.jsonl \
  --out evals/orchestrator/workflow-tool-audit.json

python3 -m unittest discover -s evals/orchestrator -p 'test_*.py' -v
```

Two runs on the same inputs produce byte-identical JSON and JSONL. The
deterministic `--patch` output contains the 38 additions only; the `chat` row's
`extra_fixes` are the two manual tool-name corrections and are not regenerated
by the analyser. The unit tests include a synthetic row with a known
contradiction: it must be classified `contradictory`, with the missing action
tool recorded. The existing `lint_gate.py` tests also pass; the gate file was
not touched.
