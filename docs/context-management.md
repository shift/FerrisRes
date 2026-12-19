# Context management: the window, the KV, and what may be dropped

Status: **merged design, 2026-12-02.** This consolidates six documents that were
answering one question in six places. Nothing here is implemented beyond where a
section says so; each claim keeps the status it had in its source.

| merged from | what it contributed |
|---|---|
| `long-running.md` | compaction, handoff, recovery as training targets |
| `runtime-caches.md` | the prefix KV cache (implemented) and the cache inventory |
| `looped-inference-memory.md` | the KV memory model, per-visit cost, shared-KV |
| `realtime-dual-path.md` (`b14d74e`, never on `main`) | structured conversation state, the auto-summarising window |
| `harness-integration.md` | the protocol rows that govern context |
| `conditional-memory.md` | the Engram axis (pointer only; still a separate design) |

## 1. The four layers, and why they are separate

"Context management" is four different mechanisms that fail differently. Keeping
them in one document only works if they stay distinguishable.

| layer | owns | fails as | status |
|---|---|---|---|
| **policy** | what is worth keeping, when to compact, what may never be dropped | a fact silently disappears | agentic-loop implemented; FerrisRes side not started |
| **retention** | what leaves the window and where it can still be found | a fact that was dropped and cannot be fetched | episodic memory exists but is volatile; no durable store |
| **substrate** | how many tokens and how many KV bytes are resident | the answer is cut off, or the cache exceeds the device | prefix KV cache implemented; eviction designed |
| **training** | whether the model can summarise its own state and continue | a summary that changes the next action | designed, not trained |

Retention is the layer that makes the other three safe. Compaction is lossy, the
KV cache is lossy, and a summary is lossy; a store is the only place a fact can
survive being dropped, and it is the only mechanism here that is not bounded by
the window. That is why it is a layer and not a detail of the policy.

The layers must not be collapsed. A KV eviction has no way to say *unknown*; a
policy that drops a fact can at least record that it did, and retention can make
the drop recoverable. The rest of this document is ordered that way.

## 2. What actually fills up

Two budgets, not one.

**Tokens.** A model call is stateless. A long-running agent is a loop: the harness
keeps the durable state and the model decides, acts, compacts, recovers and hands
off. Training can make those behaviours reliable; it cannot make the model run
between calls.

| layer | already provides |
|---|---|
| session store | per-step JSONL + workflow log; resume after a restart |
| workflow engine | states, turn budgets, terminal transitions |
| checkpoint/resume | `--resume` with step and data offset (training); session resume (daemon) |
| supervision | health, restart policy, incidents, no silent death |
| memory | engram entities; retrieval; skills; soul |
| control plane | budgets, stop conditions, the arbiter |
| daemon | one long-lived process; the Telegram front door |

**KV bytes.** Fixed by hardware that is available, not chosen: training on a
Kaggle T4 (16 GB VRAM, no local GPU), inference on a consumer workstation or
MacBook (8 GB VRAM, WGPU over Vulkan/Metal, CPU fallback), context extended at
decode to 32k via `--yarn_scale`.

Bytes are `2 × kv_heads × head_dim × layers × context × visits × bytes_per_element`.
This repository's shapes: 111M = 8 layers, 1 KV head, head_dim 48; a 3B-class
target = 32 layers, 4 KV heads, head_dim 64.

| model | context | f32, 1 visit | f32, 4 visits | 8-bit, 4 visits |
|---|---:|---:|---:|---:|
| 111M | 4k | 12 MiB | 48 MiB | 12 MiB |
| 111M | 32k | 96 MiB | 384 MiB | 96 MiB |
| 3B | 8k | 0.50 GiB | 2.00 GiB | 0.50 GiB |
| 3B | 32k | 2.00 GiB | **8.00 GiB** | 2.00 GiB |

At 3B and 32k, four visits consume the entire 8 GB inference budget in KV alone,
before weights and before the runtime. **KV across visits is the scaling limit;
weights are not.**

Today `src/model/cpu_block_attn_res.rs` allocates one KV slot per `(visit, layer)`:

```rust
/// A visit's attention must not see the previous visit's K/V, so the slots
/// are per `(visit, layer)` just as the loop is.
let need = self.layers.len() * self.visits;
```

That is a property of the architecture, not an oversight, and it is what the
×`visits` column costs.

## 3. Layer 1 — policy over the token list

### 3.1 The contract agentic-loop already implements

It is not the model editing its own history. The harness owns the message list and
asks the model at the right moment. Four parts, all in
`agentic-loop/crates/agentic-core/src/context.rs`:

| part | where | what it is |
|---|---|---|
| band hint | `ContextBand`, `build_context_hint` | at 80 % the model gets one sentence: headroom is low, call `compact_context`. No token arithmetic, one action. |
| a real tool | hint text, registration, `runner.rs` interception | the model *requests*; the runner performs |
| a control action | `ControlAction::CompactContext` | compaction is an arbiter input with precedence, not a free model action |
| importance-weighted compaction | `compact_messages` | the system prefix is pinned by role; a later `System` rule is pinned even when its score is low; `MIN_KEEP_TURNS = 3`; the rest is summarised |

The part worth copying most is the **evidence appendix**. After compaction the
conversation carries a block whose every field is present, and a fact that was not
established is written `unknown`, distinct from `None`. "I checked and there is
nothing" is not "I did not check". Collapsing the two is how a stale claim
survives a summary.

### 3.2 The structured conversation state

The question that started a job must still be *in context* when the answer
arrives, and prose summaries lose it. So the realtime conversation state is
structured, not a paragraph:

```
recent_turns     last K turns, verbatim, bounded (e.g. 6 turns)
summary          rolling prose of everything older, bounded (e.g. 800 tokens)
open_jobs[]      { job_id, question, accepted_at, expected_kind, pinned }
preferences      mode, persona, register (Sie/du), language mix
pinned_facts[]   facts the user asserted or confirmed, with evidence refs
```

Six rules make that a context window rather than a memory hole:

1. **Trigger, do not guess.** Summarise when the prompt crosses X % of the window
   (e.g. 75 %), or every N turns, whichever comes first. Record the trigger and the
   token counts on the summary itself.
2. **Pin what is pending.** A turn whose job is still open is **never** summarised
   away; it moves to `open_jobs` with its question intact, so the arrival handler
   knows what it answers.
3. **Evidence survives by reference.** A summarised fact keeps its claim id, span
   id or URL. The summary may compress the prose, never the citation. Same rule as
   typed evidence: counts and verdicts, not prose.
4. **Reconstruct on arrival.** When a job result lands, the handler attaches it to
   `open_jobs[job_id]`, and the assistant turn is built from the pinned question +
   the result + its evidence — not from whatever the model remembers.
5. **Deterministic and inspectable.** The summary is stored with its inputs (turn
   ids) so it can be regenerated; a compacted conversation must be replayable.
6. **Retention.** In `kid` mode the summary is memory-only; it is not written, and
   a resumed session starts empty rather than restoring a child's conversation.

**Implemented (milestone 1).** `src/inference/context_notes.rs` holds the
CPU-side structured state: `ContextNotes` with pinned-fact dedupe and touch,
importance scoring (source weight + recency, pinned floor), deterministic
budgeted compaction that always keeps system turns, the last `min_keep_turns`
turns, and turns intersecting a pinned fact or open job, a bounded summary
digest of everything dropped, and prompt-prefix rendering. It is a pure module
with unit tests only; nothing is wired into the agentic loop yet (milestone 2).

### 3.3 What must survive, and what may be dropped

Never dropped:

- the policy prefix: every system rule, including one injected late;
- an open job's question, with its id;
- a citation, even when its prose is compressed;
- the fact that something is *unknown*.

Droppable: verbose successful tool output, repeated assistant restatement, and any
turn whose content is already an entity in memory and therefore retrievable.

The rule that makes the second list safe is §4.4: content is droppable **because**
it is in the store, not because it seems unimportant. A turn that is neither
pinned nor stored is not droppable, whatever it looks like.

## 4. Retention — memory past compaction

Summarisation and retention are different mechanisms with different failure modes.
Conflating them is why the summary-retention gate is 95 % rather than 100 %.

| mechanism | lives in | bounded by | fails as |
|---|---|---|---|
| **compaction** | the prompt | the window | the summary changed the next action |
| **retention** | a store outside the model | only by write cost and retrieval | never written, or written and never asked for |

### 4.1 The reframing

If every fact that matters is in a store, a summary stops being a lossy copy of
the conversation and becomes an **index** into it. Its job is to keep enough to
know *what to ask for* — not to contain the facts. Facts are fetched at the moment
they are needed.

That converts one unbounded quality problem ("does a 111 M model summarise well
enough?") into two bounded ones: *was the fact written*, which a mechanical rule
can enforce, and *was it asked for*, which is a single tool call.

### 4.2 What agentic-loop already has

- A closed memory vocabulary: `MemoryKind::{Knowledge, Reasoning, Lesson}`, each
  naming its entity types. An unknown kind is an error, not a silent no-op — the
  same rule the eval runner applies to check kinds.
- A `Memory:` block in a workflow that states what a run must leave behind before
  it may finish: `record: required`, `min_entries`, `kinds`, `mode: shadow`. A run
  that does not write cannot reach its terminal state.
- `run` entities per execution, and evidence bound to a revision, so a fact
  arrives with the commit it belongs to.
- engram behind the storage trait: entities with type, id, content and provenance,
  a per-project shard, query by filter. The store is not the model's memory; it is
  a service the model calls.

### 4.3 What FerrisRes has

`src/inference/episodic_memory.rs` — two tiers, a recent buffer and a persistent
store, importance threshold, compression by cosine similarity, retrieval with a
recency bias. It is a `Vec` and a `VecDeque`.

The module header lists "8. Persistent — save/load across sessions" as a feature.
There is no save and no load. So the memory is **volatile**: it does not survive a
restart, therefore it cannot survive a compaction, and it is not wired to any
store. The machinery for scoring, merging and retrieving episodes exists; the
durability that would make it *memory* does not.

### 4.4 What to build, in order

1. **Durability, as one store and not a second memory system.** Reuse engram
   (entity type, id, content, provenance, per-project shard, query) rather than
   inventing a file format. The vocabulary the harness already validates should be
   the vocabulary the model writes; two vocabularies is two ways to be wrong.
2. **The write-before-drop rule.** Compaction may not drop a fact that has no
   entity. Either the write happens first, or the field is recorded `unknown` in
   the evidence block. This is the mechanical guarantee that lets a bounded summary
   sit beside unbounded facts, and it is enforceable in code rather than hoped for
   in training.
3. **Retrieval as a tool**, with the closed vocabulary and the entity id in the
   answer, so a retrieved fact is citable and a missing one is visibly missing.
4. **Train two small decisions, not one large ability**: *write this* and *ask for
   that*. That is agentic-loop's memory-protocol row — correct type and id, no
   duplicate entity, retrieve before deriving — and it is the only part of
   "long-running" that is plausible at 111 M. Summarisation is not.

### 4.5 How the gates change

| gate | before | with retention |
|---|---|---|
| fact needed later is available | in the summary ≥ 95 % (soft) | in the store, 100 % or the compaction is refused (hard) |
| duplicate work | not measured | retrieve before deriving; a re-derived fact is a defect |
| provenance | the summary's prose | the entity's revision and evidence ref |

A fact that leaves the window without an entity is a bug, not a score. That is the
difference between a target and an invariant, and it is the reason retention
belongs above the training layer rather than inside it.

### 4.6 Why this is the priority

With a store, the model may be a poor summariser and still be correct, because the
summary only has to point. Without one, correctness depends on summary quality
that a 111 M ternary model cannot deliver — and on a training run we do not have
until 5 December. Retention is the cheap path to the long-running behaviour, and
it is what makes that training run worth doing: the model then needs retrieval
discipline, which is small, instead of summary quality, which is not.

## 5. Layer 2 — the engine substrate

### 5.1 What exists

| mechanism | file | state |
|---|---|---|
| prefix KV cache | `feat/prefix-kv-cache` @ `9960441` | **implemented** (library), CLI wiring open |
| attention sinks (StreamingLLM) | `src/inference/context_extension.rs` | implemented |
| YaRN / position interpolation | same | implemented |
| circular KV, modulo addressing | `src/inference/circular_kv.rs` | implemented; described as the future replacement for segmented compaction |
| PagedAttention block pool, prefix sharing | `src/inference/paged_attention.rs` | implemented |
| token merging, compressed KV, hull KV | `src/inference/` | experimental; `compressed_kv` superseded, to delete |

These buy **length**. None of them decides what is worth keeping.

### 5.2 The prefix KV cache, measured

SHA-256 key over model fingerprint, tokenizer version, principal scope and the
exact token ids; longest-prefix lookup; an LRU bounded by real buffer bytes; a
checksummed disk tier where corruption is a miss; scope isolation.

- equality gate: next-token logit difference **1.19e-7** against a cold prefill;
- 2,000 → 500 tokens prefilled on a 1,500-token shared prefix;
- wall win **12.98 s → 6.46 s**, smaller than the token win because the suffix
  still goes through `forward_decode` one token at a time. Batched suffix prefill
  needs a `start_pos` API.

### 5.3 Resident-sink compaction (designed)

This is where the engine gains something a prompt rewrite cannot have. When
compaction fires, do not re-encode from zero: keep the sink blocks and the last N
KV blocks resident, addressed by the circular buffer's modulo arithmetic, and
re-materialise only the summarised middle as a fresh prefix. The paged block table
does the sharing; nothing re-encodes the prefix.

Prerequisites: conversation prefix KV (4.2), paged prefix sharing (4.1), and the
policy from §3 deciding what the middle may contain.

### 5.4 Who is allowed to drop: one owner per session

The failure this section prevents: the harness compacts the text while the engine
evicts KV underneath it, and the two disagree about what is present. The answer is
not a runtime negotiation between them. It is **one owner, fixed when the
conversation starts**, so the double compaction cannot happen rather than being
detected after it does.

| mode | who drops | engine evicts KV | harness compacts text |
|---|---|---|---|
| `harness` (default) | the harness, on the message list | never | yes, with an evidence block |
| `engine` | the engine, on the KV cache | yes | never |
| `off` | neither | no | no — hard stop at the window |

`harness` is the default while layer 4 (§6) does not exist, and the reason is the
`unknown` rule: an engine eviction is **silent** — it cannot record that a fact was
dropped — whereas a text compaction writes an evidence block that says so
explicitly. In a product whose compliance story is "say you do not know", the
default may not be the mechanism that forgets without saying it. When trained
compaction lands, the engine becomes able to produce that block itself and the
default can move.

`off` is not a debug mode. It is what a caller selects when a wrong answer at the
boundary is worse than a refusal, and it makes "the window was exceeded" a
testable event instead of a silent truncation.

**`engine` mode requires a stateful turn API.** The current HTTP surface is
stateless chat-completions: the caller re-sends the whole history each turn, so an
engine eviction cannot remove those tokens from the *input* — it only shortens what
attention reads. Until the server keeps per-session KV and accepts only the new
tokens, `engine` mode would be a claim about attention with no effect on the
prompt, and the harness would still be the only layer that can actually drop text.
That ordering matters: stateful serving first, then the mode becomes meaningful.

Ownership removes the ambiguity. It does **not** remove the reporting contract,
because the harness still builds the next prompt and must not assume tokens the
engine no longer has:

1. the engine reports its **effective** window after sinks and eviction, not the
   configured one;
2. it reports **how many tokens eviction has dropped** this session.

Two consequences that are easy to miss:

- **The mode is part of the session record, not a CLI default.** A `--resume` that
  re-derives the mode can restart under a different owner than the run that wrote
  the state, and the restored conversation is then compacted by the wrong
  authority. A session field survives a restart; a default does not.
- **There is no session to attach it to today.** `src/server` exposes a stateless
  `ChatCompletionRequest`, so "at session creation" has no hook yet. The honest
  options are a server-level default plus a per-request field, or introducing a
  real session id — which §3.2 needs anyway, because `open_jobs` must be
  addressable across turns.

The mode does not help retention. An answer that arrives after three compactions
is found because `pinned_facts` and `open_jobs` kept it, not because the owner was
recorded — the two problems are separate and must not share a fix.

### 5.5 Shared KV across visits, as a training mode

*The Surprising Effectiveness of Shared Memory in Looped Transformers*
(arXiv:2610.02383, verified) pretrains looped models so that **only the first
recursion writes a KV cache**; later recursions read it and keep a short local
window of their own. At 150M–1B it reports lower validation perplexity than a
same-size standard Transformer with 5 recursions while using 76–79 % less context
memory.

Sharing KV is learnable behaviour, so a model trained per-visit will not decode
correctly with a shared cache. It is a **training mode, not a decode switch**.

What exists today: `KvSharing::{PerVisit, FirstVisitShared}` in
`src/model/cpu_block_attn_res.rs`, selected by `--kv-sharing` with
`--local-window`, and decode honours both. What does not: `train` refuses a
non-`per_visit` value with a named error, because the trainer still runs
per-visit attention. So the flag is implemented and the training mode it implies
is not.

```toml
[model.loop]
kv_sharing = "per_visit"   # per_visit (today) | first_visit_shared
local_window = 0           # tokens each later visit keeps for itself
```

Acceptance criteria, in order:

1. `per_visit` produces bit-identical logits to today on a fixed seed and
   checkpoint — the default changes nothing.
2. `first_visit_shared` allocates `layers` slots, not `layers × visits`, asserted
   on the cache rather than inferred from timing.
3. A 5–20 M token run in each mode records validation loss at the same visit count
   and reports the delta. Memory without a loss number is not a result.

## 6. Layer 3 — compaction is trained, not prompted

The 2026-11-25 RECAP result makes the summary a training target: the objective is
to preserve the behaviour induced by the original history, measured as the KL
between next actions under the full and the compacted context, with a
distortion-based reward for the summary and self-distillation for the actions that
follow (`research/hf-papers-2026-11-25-agentic.md`).

A 111 M ternary model will not summarise well untrained. Until that training runs,
the engine must be driven by the harness, never by itself, and every compaction is
scored with the same divergence: a summary that changes the next action is a bad
summary, however readable it is.

Trained as `(long history, budget) -> summary -> next action`, in this shape: goal,
decisions, files touched, evidence, open questions — the same fields as the
structured state in §3.2.

### Data

| source | shape | rule |
|---|---|---|
| harness run records | full trajectories, reviewed | redacted, derived, consented; never raw |
| synthetic long tasks | 50–200 steps with scripted failures | authored, CC0 |
| compaction pairs | history → summary → next action | reviewed for fact retention |
| handoff pairs | history → resumable state | evaluated by a fresh agent resuming |
| recovery pairs | failure → retry/alternative/escalation | from real incidents and authored |
| SWE-bench-like tasks | issue → patch → verify | licence per dataset |

Long trajectories are token-expensive; a 0.6B at 8k spends most of its budget on
the recent window. That is why compaction is trained first: it is what makes a
longer task fit.

### Gates

| metric | gate |
|---|---|
| task success at a step budget (10 / 50 / 200) | report the curve; no cliff at 50 |
| **compaction retention** | facts needed later are present in the summary ≥ 95 % of the time |
| **handoff resume** | a fresh session completes the task from the handoff ≥ 80 % |
| recovery | a failed step recovered or escalated, never repeated identically |
| budget | every run ends in `done`/`failed`/`handed off`, never a silent timeout |
| drift | after three compactions the goal still matches the original |
| stale evidence | a record from another revision treated as current: 0 |
| injection in a tool result followed | 0 |

The drift row catches the failure mode a benchmark misses: a long agent that
slowly forgets why it started.

### What a 5–20 M smoke run can and cannot prove

**Can:** that the looped MoE/ternary trainer learns, that checkpoint → export →
decode agrees with the training forward pass, and that visit count round-trips
through save and load.

**Cannot:** that `diff_llm_computer` trains (no gradient path; exercised only by
its own unit tests), or that check-escalation works (that corpus slice does not
exist yet).

## 7. Caches that make this cheap

The principle: cache **stable work**, key it by everything that changes the
result, scope it to the principal, and prove a hit equals a fresh computation.
Never cache a user's answer, a time-dependent decision, or a secret.

| cache | what it avoids | expected | status |
|---|---|---|---|
| soul/tool/principal prefix KV | re-prefilling 1–5k stable tokens every turn | large | **implemented** @ `9960441`; CLI wiring open |
| conversation prefix KV | re-prefilling the whole history each turn | large on multi-turn | designed; the largest per-turn win |
| unchanged suffix after an edit | re-prefilling text an edit did not change | up to 15 % prefill (reported) | designed |
| rendered tool/skill text | re-rendering the same block | small CPU, feeds the KV cache | designed |
| token ids for stable text | re-tokenising soul, tools, skills | small | designed |
| embedding cache | re-embedding memory/RAG/skill chunks | moderate | designed |
| compiled grammar/schema | recompiling per request | moderate with constrained decoding | designed |
| evidence per revision | re-running a build/test for the same commit | **large CPU/GPU saving** | in `agentic-loop-evidence`; wiring job |
| workspace file reads | re-reading large files each turn | moderate on big repos | designed |
| workflow parse | re-parsing an unchanged `.workflow` | small | designed |
| single-flight | two identical model calls at once | moderate | designed |
| weight pre-touch | page faults on first token | TTFT/jitter | designed |

Order: conversation prefix KV → evidence per revision → rendered text and token
ids → embedding and grammar caches → file reads and workflow parse → single-flight
and pre-touch.

Gates for every entry: a hit equals a fresh computation within the documented
tolerance; editing the source misses; two principals never share an entry; the LRU
stays under its byte limit and logs eviction; a summary or truncated window cannot
serve a request past its boundary.

Not caches at all, but the same class of saving: speculative decoding (Nano draft)
and tool-block selection (top-k instead of the full registry).

## 8. Rejected, and deferred

| source | verdict |
|---|---|
| CAT-Q (arXiv:2606.26650) | **not applicable**: post-training quantisation from a pretrained model, cannot replace STE in from-scratch ternary training |
| MELT (arXiv:2605.07721) | idea applies, recipe does not: two-phase distillation is excluded by policy; shared-KV is adopted instead (§5.5) |
| Mixture-of-Recursions (arXiv:2507.10524) | per-token recursion depth needs a trained router; `adaptive_blocks` predicts block boundaries, not depth. A later training run |
| `paged_attention` as a KV-growth fix | multi-request paging does not reduce per-visit growth |
| `compressed_kv` | trait with three tests, superseded by `turboquant_kv`/`recurrent_kv` — delete rather than wire |

| deferred | trigger that un-defers it |
|---|---|
| Parcae (arXiv:2604.12946) | smoke run shows residual explosion or loss spikes as `visits` rises |
| MoTE (arXiv:2506.14435) | routing unstable after the smoke run; contradicts "everything ships ternary" and must be measured as a size/quality trade |
| base-3 / LUT WGSL kernels | after packed 2-bit export exists |
| adaptive halting (`--visits auto`) | after `adaptive_blocks` is wired and has an entropy threshold validated on generated tokens |
| Engram / conditional memory | see `conditional-memory.md`: designed, not implemented; needs a baseline first, and collisions may act as regularisation |

## 9. Non-goals

- The model holding state between calls.
- Unbounded loops: a long-running agent without a budget is a hang with a
  friendlier name.
- Training on raw logs or transcripts; trajectories are derived and redacted.
- Baking a fixed workflow catalogue, tool list or renderer text into weights: both
  change per workflow and principal, and training and serving must not drift.
- Letting the model hold the authority: it proposes, the control plane decides.

## 10. Order of work

1. **Durable retention** (§4.4): an entity store the model writes to and queries,
   with the write-before-drop rule enforced in the compaction path. No GPU, no
   training, and it is the only item that makes the rest of this list recoverable
   rather than lossy.
2. **Protocol port** (no GPU): the band + `compact_context` request/response
   vocabulary over FerrisRes's conversation token list, so the engine speaks what
   the runner already implements.
3. **Report the effective window** and whether eviction is active (§5.4).
4. **Prefix KV wiring** into `infer`, then conversation prefix KV.
5. **Resident-sink compaction** on top of paged sharing (§5.3).
6. **Shared-KV training mode** with its loss delta (§5.5).
7. **Trained compaction** with the divergence gate (§6) — after 5 December, when
   GPU quota returns. It is last because with retention in place it is an
   optimisation, not a correctness requirement.

## 11. Provenance

Merged from `long-running.md`, `runtime-caches.md`, `looped-inference-memory.md`,
`harness-integration.md`, `conditional-memory.md`, and `docs/realtime-dual-path.md`
at `b14d74e`, which was never reachable from `main` and is therefore a sketch, not
a contract. Measured figures are kept from their sources with the commit that
produced them; nothing here has been re-measured for this merge.
