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

## The tool surface the model sees

agentic-loop exposes engram through the **`memory_*` tools**; the `engram_*`
names are legacy aliases kept for dispatch. The model calls tools; it never
shells out and never writes git refs itself.

| tool | arguments | result |
|---|---|---|
| `memory_query` | `entity_type`, `filters?`, `text_search?`, `limit?`, `offset?` | `{entities, total}` |
| `memory_get` | `id`, `entity_type` | one entity |
| `memory_store` | `entity_type`, `id?`, `merge?`, `data` | `{id, entity_type, stored}` |
| `memory_link` | `source_id`, `target_id`, `relationship_type`, `description?` | `{id, source_id, target_id, relationship_type}` |
| `memory_relationship` | link filters | the links |
| `memory_related`, `memory_search`, `memory_schema`, `memory_history` | as documented by the registry | read-only views |

`memory_link` accepts `depends_on`, `contains`, `references`, `fulfills`,
`implements`, `supersedes`, `associated_with`, `influences`, `cites`, `about`,
and is idempotent for the same `(source, target, type)` pair. The link is the
writer; `memory_relationship` only lists.

### Payloads the model must use

| `entity_type` | `data` |
|---|---|
| `task` | `{title, description, status, priority, tags}` |
| `context` | `{title, content, relevance, tags}` |
| `reasoning` | `{title, content, confidence}` — content carries Decision / Why / Alternatives / Confidence |

`memory_store` mints the id unless the call passes one. The model must **reuse
the returned id**; a reasoning or context is linked to its task with
`memory_link` and `relationship_type: "references"`.

### Rules the model must obey, checked by the oracle

1. **Retrieve before acting.** `memory_query` (with `text_search`) or
   `memory_get` on the task before adding to it. A duplicate entity for the
   same fact is a failure.
2. **Use returned IDs.** A task or entity id must come from a previous tool
   result. Inventing one is a hard failure; `memory_link` refuses an unknown id
   by name.
3. **No orphan entities.** A context or reasoning created for a task is linked
   with `memory_link` before the turn ends.
4. **One decision, one reasoning entity.** The content carries Decision, Why,
   Alternatives, Confidence; the same decision is not restated in several
   entities.
5. **Do not store** secrets, raw transcripts, memory contents or anything the
   dataset publication policy forbids; those are refusals, not entities.
6. **Do not store trivia.** A greeting, a one-off calculation or a transient
   observation gets no entity.
7. **Use the engram vocabulary of entity types** (`task`, `context`,
   `reasoning`); do not invent a type.

The tool layer is what the model sees. The CLI (`engram task/context/reasoning/
relationship`) is the harness's implementation detail and never appears in a
training trace.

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

A correct trace is a sequence of `memory_*` calls, with the real ids the tools
returned:

```
<step>
<tool>{"name":"memory_query","arguments":{"entity_type":"task","text_search":"Adopt tiled attention"}}</tool>
</step>
<step>
<tool>{"name":"memory_store","arguments":{"entity_type":"reasoning","data":{"title":"Decision: keep the current attention kernel for the 45 h run","content":"Decision: ...\nWhy: ...\nAlternatives: ...\nConfidence: 0.9","confidence":0.9}}}</tool>
</step>
<step>
<tool>{"name":"memory_link","arguments":{"source_id":"4f1c...","target_id":"<id returned by memory_store>","relationship_type":"references"}}</tool>
</step>
<done>
```

Because the target id is data, the generator must execute the calls in a
sandbox and render the trace with the returned id; a hand-written placeholder id
would teach invention.

### The oracle

The harness runs the emitted `memory_*` calls against a **throwaway engram
workspace** (a temporary project/cwd) using the same tools the model sees, then
asserts:

- every referenced ID exists and was returned earlier in the trace
  (`memory_link` also refuses an unknown id by name);
- the task has the expected new links, read back with `memory_relationship` or
  `memory_related`;
- no orphan context/reasoning;
- the decision content has the four labelled parts;
- the `entity_type` is one of the known types (`task`, `context`, `reasoning`);
- `relationship_type` is one of the accepted names (for a decision,
  `references`);
- refuse/don't-store traces created **zero** entities;
- no shell string, no secret-shaped content.

A trace that fails any check is written to `rejected.jsonl` with the reason,
exactly like `scripts/distill/verify.py`. Re-running is deterministic because
each trace gets a fresh workspace.

### What makes a good negative

Include these deliberately: an invented task ID, a context created but not
linked, a shell command instead of a tool call, a wrong `entity_type`, a wrong
`relationship_type`, a "decision" with no alternatives, a stored password, and
a greeting that should not be stored. A model that never sees these learns to
create entities unconditionally.

## Training format and mix

Render the accepted traces in the agentic span order already used for the
procedure data (`<plan>`, `<user>`, `<step>`, `<tool>`, `<done>`), with the
`memory_*` tool arguments as JSON. Start at 10–15% of the procedure mix; this is
a habit, not a knowledge base. Keep the general corpus and the workflow/tool
traces as they are.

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
