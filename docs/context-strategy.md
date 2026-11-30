# Context for a tool-calling model: what to change, in what order

FerrisRes exists to run agentic turns. That use has an unusual shape: **long
prefill, short decode, every turn, with the same static prefix**. A chat model
pays once per conversation; a tool-calling model pays the whole prompt again on
every step, because each step is a new call.

This changes what "increase the context" means. Three of the four cheapest wins
are not in the model at all.

## What the prefix actually costs today

| item | size | when |
|---|---|---|
| `docs/principles.md` injected into the system prompt | 5,765 bytes ≈ 1.5 k tokens | every call |
| the whole tool registry with descriptions | 17.9 KB of prose; more as JSON schemas | every call, in the worst case |
| report from a workflow step | typically 2–3 k tokens | every step |
| tool results | unbounded per call; truncated per tool | grows with the task |

Roughly **10–14 k tokens of fixed overhead** before the agent does anything. On a
111 M model with a 32 k window that is a third of the context spent describing
the toolset.

## Harness levers — cheapest, do first

### H1. Send the granted tools, not the registry

A workflow step declares its `Tools:` grants. The prompt must carry **the tools
that step may call**, not all 85. This is not a optimisation of the model; it is
the model being told the truth about its capabilities. The registry listing is
for discovery, and `tool_search` exists for the case where the granted set is
wrong.

**Acceptance:** a step granted 6 tools emits 6 schemas; the prompt size for that
step drops by the measured difference; a step that needs an ungranted tool still
gets a named refusal, not a missing function.

### H2. Budget tool output in tokens, not bytes

A `grep` over a large tree can return tens of thousands of characters. Cap it,
summarise head and tail, and **store the full result by reference** with a handle
the model can retrieve. Typed evidence already works this way; prompts should too.

**Acceptance:** the prompt builder reports per-call observation tokens; a call
that exceeds its budget is truncated with the truncation recorded (as
`file_read` already does), never silently shortened.

### H3. Prefix reuse across turns

The static prefix is identical every turn. Without KV checkpointing, a 128 k
context means a full prefill per step, which makes long context unusable
regardless of KV size. The local `llama-server` on gw already demonstrates the
value: 0.94 prompt-cache hit rate.

**Acceptance:** a second turn with the same prefix reports a prefill that is a
fraction of the first, measured, not assumed.

## Model levers — ranked by payoff per unit of work

| # | change | gain | cost | state |
|---|---|---|---|---|
| M1 | **3:1 hybrid linear attention** | 4× KV **and** O(n) prefill in 3/4 layers | new layer type + training | decision A1, **being built** |
| M2 | 8-bit KV | 4× | `turboquant_kv` exists, unreferenced | cheap, needs a loss check |
| M3 | shared KV across visits | removes `visits×` (2–4×) | `KvSharing::FirstVisitShared` | **done, decode-side** |
| M4 | cross-layer KV sharing | 2× at 8 layers | `num_kv_shared_layers` | partially wired |
| M5 | YaRN / position interpolation | 2× with a short fine-tune | `--yarn_scale` | available now |
| M6 | sliding window + sink tokens | bounded KV | loses mid-context recall | not built |
| M7 | sparse top-k indexer | large above 128 k | training + kernel | deferred (A4) |

Arithmetic for the first three on our shape (8 layers, 1 KV head, head_dim 48,
32 k, 4 visits, f32): **384 MiB → 6 MiB.** At 128 k that is 24 MiB instead of
1.5 GiB. That is the entire case for M1 in one line.

## The ladder

| target | changes | KV at that length |
|---|---|---|
| 32 k (today) | — | 384 MiB (f32, 4 visits) |
| 64 k | M5 + M2 | 192 MiB |
| 128 k | + M1 + M3 | **24 MiB** |
| 256 k+ | + M6 or M7 | bounded |

## What to measure before anything else

Instrument once, then decide:

1. **prompt tokens by component** (principles, tool schemas, history, observations)
   on a real dogfood turn — this is the number that decides H1 and H2;
2. **prefill time vs context length** on the current model, to see the quadratic
   term rather than assume it;
3. **KV bytes per token at each visit count**, to confirm M3's saving in a
   running process, not in arithmetic.

## The honest caveat

A 111 M model with 128 k of context can attend to 128 k and still fail to use it.
Retrieval quality, not window size, is what breaks first at this scale. That is
why the ordering puts H1 and H2 ahead of M1: reducing what the model must hold is
solvable today, whereas a larger window mostly gives it more to be confused by.

The corollary: do not claim a context increase as a capability increase. The
claim is "the same tokens cost less memory and less prefill time", which is
measurable, and separate from "the model uses the extra room well", which needs
an eval we do not yet have.
