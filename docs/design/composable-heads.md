# Composable heads

Status: **design + prototype, 2026-12-19.** The prototype is
`src/inference/head_dispatcher.rs` (dispatcher, AST grammar head, tests). It is
not wired into the generator; the wiring plan is at the end.

## Why

A head is currently terminal: the LM head samples a token and the step ends.
But several heads are really sub-generations - an AST head emits a whole typed
node, a vision head emits a grid of codebook tokens, a tool-intent head emits a
JSON call. Each needs its own logit constraints, its own stopping rule and its
own output encoding, and the LM must resume afterwards as if the structure had
been part of its own stream.

Composable heads make that nesting explicit: a head can call another head, the
callee owns the logits while it runs, and its output is injected back into the
token stream before control returns to the caller.

## The head protocol

`ComposableHead` (prototype: `src/inference/head_dispatcher.rs`) has four
members:

| member | role |
|---|---|
| `open_token(&self) -> &str` | the token that, sampled by the parent, enters this head |
| `close_token(&self) -> &str` | the token that, sampled while this head is active, leaves it |
| `mask_logits(&self, logits: &mut [f32], state: &HeadState)` | restrict the next-token distribution to what this head allows |
| `encode_output(&self, tokens: &[u32]) -> Vec<u32>` | map the tokens emitted while active to the tokens that represent the output in the stream |

**Input source.** A head reads the same things the LM head reads: the hidden
state produced by the shared model for the current position, the shared KV
prefix, and its own `HeadState` (`depth` plus an opaque `counters` stack). It
has no private weights path in the prototype - a head is a policy over the
existing logits, not a second model. Heads that do need their own projection
(e.g. `VisionHead` in `src/model/generation_head.rs`) consume the hidden state
before masking.

**Output encoding: tokens vs structure.** A token-based head (AST grammar,
tool-intent grammar) emits ordinary vocabulary tokens, so `encode_output` is
the identity: the tokens are already the stream. A structure head may encode
its result as a canonical token sequence (for example the AST node ids from
`AstHead::tokenize` in `src/inference/formal.rs`). The invariant that makes
this safe:

> Every token that occupies a KV position appears exactly once in the stream,
> in order. `encode_output` is therefore a lossless canonicalisation of what
> the head already fed through the model. A head that wants to inject *new*
> tokens feeds them through the model itself before popping - it never appends
> tokens at pop time that were not attended to.

**Logit mask.** `mask_logits` sets disallowed entries to `f32::NEG_INFINITY`
and leaves allowed entries untouched, so the LM's relative preferences survive
inside the grammar. Masking is applied to the raw logits, before top-k/top-p
(see the wiring plan).

## HeadDispatcher

`HeadDispatcher { stack: Vec<HeadFrame> }` owns a stack of active heads. Each
`HeadFrame` holds the boxed head, its `HeadState` and the tokens it emitted.

Invariants:

- **The top owns the logits.** `route_logits` applies exactly the top frame's
  mask. With an empty stack it is a no-op: the LM head is unconstrained.
- **An empty stack is the LM head.** `push` enters a nested head; `pop` leaves
  it and returns `encode_output(emitted)` (`None` when already empty).
- **Nesting is LIFO and depth-bounded.** `depth()` is the number of active
  heads; each frame's `HeadState::depth` is its 1-based nesting level. A depth
  cap (e.g. 8) belongs in the wiring to rule out a head that opens itself
  forever.
- **Return appends before the parent resumes.** The caller appends the value
  returned by `pop` to the stream, then continues sampling from the parent.
  For the identity encoding this is just the buffered tokens in order, so
  `LM(a) -> head(b, c) -> LM(d)` yields `a b c d`.

Sketch of one step:

```
mask = dispatcher.active().map(|h| h.mask(state)).unwrap_or(no_mask)
logits = model.decode(last_token)
dispatcher.route_logits(&mut logits)      // top head's mask
token  = sample(logits)
if token == top.close_token               // head is done
    stream.extend(dispatcher.pop())       // encoded output, appended once
else
    dispatcher.accept(token)              // record while active
stream.push(token) if no head was active // LM tokens go straight out
kv.append(...)                            // every sampled token, always
```

The sampled token is always fed through the model, whether it belongs to the
LM or to a nested head; that is what keeps the KV cache and the stream in sync.

## KV cache interaction

There is **one** KV cache (`CpuModelKVCache` in `src/inference/cpu_generator.rs`)
shared by all heads. A head call is ordinary incremental decoding:

- Positions continue monotonically across the head boundary. The head's tokens
  are appended to the same per-layer caches the LM uses.
- **No re-prefill on return.** Popping a head does not touch the cache. The
  parent's next step attends over the head's tokens as context, which is how
  the structure is injected into the stream: the LM sees it through attention,
  not through a spliced embedding.
- **Abort is a truncate, not a reset.** If a head is abandoned (depth cap,
  stop sequence, error), truncate the cache to the length recorded at `push`
  (`CpuLayerKVCache::truncate` / `CpuModelKVCache::truncate_all`) and discard the
  frame. Nothing else needs undoing.
- **Looped visits.** `CpuBlockAttnResModel` is looped, and the cache is indexed
  per `(visit, layer)` (`cache_idx = visit * num_layers + layer_idx`), grown by
  `ensure_layers(num_layers * visits)`. Every nested decode costs `visits`
  forward passes, so a head call consumes `tokens * visits` extra visits. The
  dispatcher inherits the current visit schedule; returning does not reset the
  visit counter or the block/shared-KV state. A per-call visit budget prevents
  a nested head from starving the parent.

## Grammar masking for the AST head

`AstGrammarHead` implements the JSON-ish node grammar over a 10-token
vocabulary (`{ } [ ] : , " digit char <eos>`). Its whole state is the frame
stack in `HeadState::counters`:

```
root                 -> value | (after value) eos
object {             -> "key" | }
object key           -> :
object :             -> value
object value         -> , | }
array [              -> value | ]
array value          -> , | ]
string "             -> chars | "
number digit         -> digit | (, | } | ] | eos)
```

`transition(counters, token) -> Option<Vec<usize>>` is the single source of
truth: the mask allows a token exactly when `transition` returns `Some`, and
`advance` commits exactly that state. That makes the mask deterministic and
side-effect free, and it gives the property the tests pin down: `{` then `}`
is allowed, `{` then `]` is blocked, and a trailing comma before `]` is
blocked.

For a real typed AST head the vocab is `AstNodeType` ids (see `AstHead` in
`src/inference/formal.rs`) and the frame stack tracks which child slots are
open; the protocol is unchanged.

## Worked examples

### LM -> AST -> LM

```
stream:  ... <ast> { "fn" : [ 1 , 2 ] } </ast> ...
stack:   [] -> [ast] ---------------------------> []
logits:  LM    grammar-masked (AST owns)          LM
```

1. The LM samples `<ast>`; the dispatcher pushes `AstGrammarHead`.
2. Each AST token is sampled under the grammar mask, fed through the model,
   and recorded in the frame. The LLM head is not consulted.
3. The AST head samples `</ast>`; `pop` returns the encoded node sequence,
   which is appended to the stream.
4. The LM resumes at the next position. Its attention already covers the AST
   tokens, so the parsed structure is in context; no re-prefill happened.

### LM -> vision head

The LM samples `<vision>`; `VisionHead` (CPU projection over the hidden state)
emits VQ-VAE codebook tokens row by row under a mask restricted to codebook
indices. The grid is `grid_size * grid_size` tokens, all fed through the shared
cache. `encode_output` returns the grid ids. If the vision head is meant to be
non-streaming (one image per call), the caller runs it for `grid_size^2` steps
and pops; the LM then resumes with the image tokens in its context. Vision
tokens are just tokens, so a mixed stream `text image text` needs no new cache
machinery.

### LM -> tool-intent

The LM samples `<tool_call>`; a tool-intent head masks to the registered tool
names and then to each tool's argument schema (the AST grammar specialised to
JSON). The head emits the call, `tool_search::parse_tool_call_blocks` parses it,
and `pop` returns the canonical `<tool_call>{...}</tool_call>` encoding. The
tool result is then injected as ordinary tokens before the LM continues.

## Wiring plan (not in this prototype)

1. **Tokenizer.** Add `<ast>` / `</ast>` (or map heads onto existing special
   tokens) to `SPECIAL_TOKENS` in `src/tokenizer/mod.rs`. This changes the fixed
   special-token block and therefore the tokenizer version; do it once, not per
   head.
2. **Generator.** In `CpuTokenGenerator` (`src/inference/cpu_generator.rs`),
   insert `dispatcher.route_logits(&mut logits)` between `decode_impl` /
   `prefill_impl` and `LogitProcessor::process_and_sample`, and
   `dispatcher.accept(token)` after sampling. Map open/close token ids to
   pushes/pops.
3. **Mask order.** Route before temperature/top-k/top-p so filtering cannot
   resurrect a masked token; penalties may still apply to allowed tokens.
4. **State advance.** After accepting a token, call the active head's grammar
   update (`AstGrammarHead::advance`); the prototype exposes
   `HeadDispatcher::active_state_mut` for this.
5. **Guards.** Depth cap, per-head visit budget, rollback on abort, and a
   stop condition when a head has not emitted its close token.
6. **Tests.** Extend the prototype tests with a generator-level test: a scripted
   LM opens a head, the head emits a fixed structure, and the LM's next logits
   see it in the KV prefix.
