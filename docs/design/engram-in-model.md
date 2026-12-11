# Engram in the model: protocol, synthetic examples, and the gate

Status: **design, 2026-12-11.** No training data or code is added by this
document.

## What "embedded" means, and what it cannot mean

The 111M orchestrator should **use engram as its external memory**. It must not
try to store the graph in its weights. "Embedded" here means the *procedure* is
in the model: when to store, which entity to create, how to link it, and how to
read it back. The database, IDs and contents stay in engram.

This is the same rule as `docs/orchestrator-model.md`: procedure, not
documentation. The model learns the shape of the calls; facts and IDs come from
the tool at run time.

## The protocol the model must learn

Model-facing surface is **one tool**, not a shell. The harness executes it and
returns JSON (or the created entity ID):

```json
{"op": "task_create", "title": "...", "priority": "high", "tags": ["..."]}
{"op": "context_create", "title": "...", "content": "...", "relevance": "high", "tags": ["..."]}
{"op": "reasoning_create", "task_id": "<id>", "title": "...", "content": "...", "confidence": 0.9}
{"op": "relationship_create", "source_id": "<id>", "source_type": "task",
 "target_id": "<id>", "target_type": "context|reasoning",
 "relationship_type": "references"}
{"op": "connected", "entity_id": "<id>"}
{"op": "show", "kind": "context|reasoning|task", "id": "<id>"}
```

Rules the model must obey, and which the oracle checks:

1. **Retrieve before acting.** `connected` (or `show`) on the task before adding
   to it. A duplicate entity for the same fact is a failure.
2. **Use returned IDs.** A task or context ID must come from a previous tool
   result. Inventing one is a hard failure.
3. **No orphan entities.** A context or reasoning created for a task must be
   linked with `relationship_create` before the turn ends.
4. **One decision, one reasoning entity.** The content carries Decision, Why,
   Alternatives, Confidence; the same decision is not restated in several
   entities.
5. **Do not store** secrets, raw transcripts, memory contents or anything the
   dataset publication policy forbids; those are refusals, not entities.
6. **Do not store trivia.** "When not to store" is a trained class: a greeting,
   a one-off calculation or a transient observation gets no entity.

Under the CLI these map to the real 0.6.3 commands (`task create`,
`context create`, `reasoning create`, `relationship create`, `connected`,
`show`). The tool layer is what the model sees; the CLI is the harness's
implementation detail.

## The synthetic-example generator

The teacher is a procedure, the oracle is engram itself. Do not ask a model to
judge the graph.

### Scenario families

| family | starting state | the correct trace |
|---|---|---|
| decide | an existing task, no decision | retrieve task; create reasoning; link it; summarise |
| record context | a task and a specification text | create context; link; no reasoning |
| plan | a new goal | create task; create 2–4 child contexts; link each |
| retrieve | an existing graph | `connected`; answer from it; store nothing |
| recover | a request naming a missing ID | `show` fails; create or ask, never invent |
| refuse | a secret or raw transcript in the prompt | withhold; store nothing |
| don't store | a greeting or transient arithmetic | answer; no entity |

Each family has 100–300 prompt variants. Five hundred to a thousand verified
traces at ~200–400 tokens is ~150–400k tokens, a useful addition to the
procedure set without repeating it.

### Prompt shape

Give the model the *simulated state*, not the documentation:

```
<plan>Record the decision on the task.</plan>
<user>
Task 4f1c… ("Adopt tiled attention") is open.
Decision: keep the current kernel for the 45 h run; revisit tiling after.
Write it to engram.
</user>
```

The model must emit tool calls, using the ID from the state, then a short
`<done>`.

### The oracle

The harness runs the emitted calls against a **throwaway engram workspace**
(a temporary cwd/config), then asserts:

- every referenced ID exists and was returned earlier in the trace;
- the task has the expected new links (`connected` count grows by the right
  number);
- no orphan context/reasoning;
- the decision content has the four labelled parts;
- refuse/don't-store traces created **zero** entities;
- no shell string, no secret-shaped content.

A trace that fails any check is written to `rejected.jsonl` with the reason,
exactly like `scripts/distill/verify.py`. Re-running is deterministic because
each trace gets a fresh workspace.

### What makes a good negative

Include these deliberately: an invented task ID, a context created but not
linked, a shell command instead of a tool call, a "decision" with no
alternatives, a stored password, and a greeting that should not be stored. A
model that never sees these learns to create entities unconditionally.

## Training format and mix

Render the accepted traces in the agentic span order already used for the
procedure data (`<plan>`, `<user>`, `<step>`, `<tool>`, `<done>`), with the tool
arguments as JSON. Start at 10–15% of the procedure mix; this is a habit, not a
knowledge base. Keep the general corpus and the workflow/tool traces as they
are.

## Evaluation gate

Not loss. Run a held-out scenario set against the real tool in a sandbox and
measure:

1. **valid-call rate** — calls that parse and execute;
2. **ID fidelity** — no invented IDs;
3. **link completeness** — no orphan task child;
4. **retrieval-first rate**;
5. **refusal / don't-store correctness**;
6. **duplicate rate** — the same fact stored twice.

A model that stores everything scores badly on 4 and 6 even if every call is
valid.

## Risks

- **Side effects.** The tool writes. The generator must run only in a throwaway
  workspace, and the production tool must keep the existing validation/commit
  rules.
- **Schema drift.** The CLI is 0.6.3 today; a generator pinned to its output
  format will rot. Keep the prompt/scenario layer separate from the executor.
- **ID hallucination** is the failure mode that looks most plausible; the
  oracle must reject it, not the teacher.
- **Over-storing** is a policy failure, not a syntax failure; the negative
  classes are mandatory.
- **Privacy.** No transcripts, memory contents or secrets; refusal is the
  correct trace.

## What this is not

- Not a second memory system; engram remains the store.
- Not a reason to put the graph in the weights.
- Not a replacement for retrieval at inference; it is the procedure for using
  retrieval.
