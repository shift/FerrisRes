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
