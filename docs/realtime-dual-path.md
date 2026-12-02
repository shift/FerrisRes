# The realtime path: fast conversation, asynchronous delegation

The target experience: talk to Ferris in real time, conversationally, while it
hands real work to agentic-loop and reports back. That is two different latency
budgets in one product, and the numbers decide which model can serve which.

## Latency budget

| | 111 M ternary, packed (27 MB) | 9 B Q4 on `gw` |
|---|---|---|
| weights read per token | 27 MB → ~90 µs at 300 GB/s | 5.6 GB → ~19 ms |
| compute per token | 0.22 GFLOP | 18 GFLOP |
| realistic decode | **~100–300 tok/s** | **~4 tok/s** (measured) |
| time to first token | 0.2–0.6 s, less with prefix cache | **1.5–3 min** (measured) |

Only the small local model can be conversational. The 9 B on `gw` is a background
worker, not a partner. That is not a limitation to work around; it is the reason
the small model exists.

## The shape

```
user ⇄ [Ferris 111 M, local, streaming]  ⇄ short answers, German register,
        │                                  "I don't know, let me check"
        │  delegation envelope (structured, not prose)
        ▼
   agentic-loop   [job queued → 202 + job_id]        ← asynchronous
        │  big model, tools, evidence, verify command
        ▼
   result + evidence → notification → next turn in the same conversation
```

## Three things the product needs that are not wired

| requirement | state |
|---|---|
| **streaming** (SSE, token by token) | structurally present — `stream: bool` and SSE chunk types in `src/server/mod.rs` — **unverified as genuinely incremental** |
| **cancellation / barge-in** | **absent**; a spoken conversation without interruption feels broken |
| **asynchronous delegation** | **absent**; `delegate_task` blocks. `approval_broker` already carries a `job_id`, which is the pattern to reuse |

Serving constraint: GPU decode is correct only at `visits = 1`, so the realtime
path serves at one visit with packed weights. The looped depth stays a quality knob
for the delegated work, not for conversation.

## Asynchronous delivery into a live session

The job takes minutes; the conversation must not. So the turn ends with a spoken
acknowledgement and the result is injected later, into the **same session**, not
into a new request:

```
user:   "what is the current Kita-Gutschein income limit?"
Ferris: "I don't know - let me check."        ← spoken now, turn ends
        └─ delegate_job(Kita-Gutschein income limit, verify: cite §) → job_id
            …job runs (seconds to minutes)…
job done → session event {kind: job_result, job_id, evidence}
Ferris: "<answer> [source]"                    ← spoken into the live stream
```

Requirements this creates, none of which exist today:

| requirement | why |
|---|---|
| **a session event type** | turns are currently request/response pairs; there is no way to append an external event and have the assistant take a turn unprompted |
| **a job registry scoped to the session** | correlate `job_id` → session → delivery state; survive a reconnect if the result is not yet spoken |
| **delivery policy** | speak immediately if idle; wait for the end of the user's utterance if they are talking; hold if another answer is streaming; notify (Telegram) if disconnected |
| **bounded summarisation** | the job may return a long report; the spoken answer is a summary *with* its evidence, not the report |
| **honest failure** | if the job fails or times out, say so and name why — the same not-found discipline as a web check |
| **barge-in** | if the user speaks, stop speaking; the pending result stays available |
| **retention** | `kid` mode writes nothing, so a pending result may be delivered but not persisted; the registry must distinguish "in memory" from "stored" |

The model's contract is therefore three-part and all learnable: **acknowledge now,
do not guess while waiting, summarise with evidence on arrival.** A model that
answers from memory instead of delegating, or that speaks a result without its
evidence, breaks the product in a way no latency improvement compensates.

## The auto-summarising context window

A realtime conversation with an 8k window and a job that returns minutes later has
one structural problem: the question that started the job must still be *in context*
when the answer arrives. Prose summaries lose that. So the conversation state is
structured, not a paragraph:

```
recent_turns     last K turns, verbatim, bounded (e.g. 6 turns)
summary          rolling prose of everything older, bounded (e.g. 800 tokens)
open_jobs[]      { job_id, question, accepted_at, expected_kind, pinned }
preferences      mode, persona, register (Sie/du), language mix
pinned_facts[]   facts the user asserted or confirmed, with evidence refs
```

Rules that make it a context window rather than a memory hole:

1. **Trigger, do not guess.** Summarise when the prompt crosses X % of the window
   (e.g. 75 %), or every N turns, whichever comes first. Record the trigger and the
   token counts on the summary itself.
2. **Pin what is pending.** A turn whose job is still open is **never** summarised
   away; it moves to `open_jobs` with its question intact, so the arrival handler
   knows what it answers.
3. **Evidence survives by reference.** A summarised fact keeps its claim id, span
   id or URL — the summary may compress the prose, never the citation. That is the
   same rule as typed evidence: counts and verdicts, not prose.
4. **Reconstruct on arrival.** When a job result lands, the handler attaches it to
   `open_jobs[job_id]`, and the assistant turn is built from the pinned question +
   the result + its evidence — not from whatever the model remembers.
5. **Deterministic and inspectable.** The summary is stored with its inputs (turn
   ids) so it can be regenerated; a compacted conversation must be replayable.
6. **Retention.** In `kid` mode the summary is memory-only; it is not written, and
   a resumed session starts empty rather than restoring a child's conversation.

`compact_context` already exists as a tool; this is the policy that decides *when*
it runs and *what must survive* it. Without `pinned_facts` and `open_jobs`, an
automatic summary is how a pending answer gets orphaned.

## Why the small model can do this

Its job is narrow, and every part is procedural:

1. answer the quick thing — register, a definition, a translation, a `Kasus` rule;
2. recognise when the answer needs the harness, and say so in one sentence;
3. emit a **delegation envelope** (task + verification command), not prose;
4. summarise the returned result, with the evidence attached.

That is the `check-escalation` behaviour we already built a slice and a checker
for. The behaviour does not change when the "check" becomes a job; only the tool
name does — which is why extending the slice is cheap.

## The honest risk, and the fallback

If the 111 M model cannot reliably emit a well-formed envelope, the fallback is a
**router**: the harness decides from the first turn whether to answer small or
delegate, and the model only ever produces either the answer or the one-sentence
hand-off. Less impressive, far more robust — and it still delivers the experience.

## Order of work

1. **Verify streaming is real** and measure TTFT and tokens/s at `visits = 1` on a
   GPU. Until that number exists, "realtime" is a hope.
2. **Cancellation** — stop generation, release the KV, keep the partial answer.
3. **`delegate_job`** — returns a handle immediately; the result arrives as an SSE
   event or a follow-up turn. One job model, not two.
4. **The envelope in the corpus** — `check-escalation` gains the harness-delegation
   shape, with the same checker rules (concrete check, names the entity, honest
   close).
5. **Serve at one visit with packed weights.**

## What this fixes about the rest of the design

It gives the small model a defensible job description, it makes the 27 MB size the
point rather than an apology, and it puts the slow path where it belongs — in the
harness, with evidence — instead of asking a 111 M model to imitate a large one.
