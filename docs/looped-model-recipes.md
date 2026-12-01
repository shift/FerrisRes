# Recipes taken from a looped-MoE fine-tune

A public model card describes a 26 B looped MoE (24 layers, middle layers 6–17
run three times with shared weights, routed experts at 4-bit, a learned loop
gate, a 3-layer MTP drafter, 1 M context) whose variant was produced by
**updating only the 168 attention projection tensors** and leaving 1 130 other
tensors byte-identical — for 43 % fewer reasoning tokens at 100.5 % of base
accuracy.

That is close enough to our architecture to be worth mining, and far enough away
(30× our parameters, hardware we do not target) that nothing transfers whole.
Five recipes are worth taking. Each names what it changes here and the test that
would justify or refuse it.

The source's own benchmarks are self-reported, single-run at `T=1.0`, and its
**agentic software-engineering suites are explicitly unmeasured** — which is our
primary use case. Treat the numbers as a hypothesis, not as evidence.

## R1. A loop gate with an effort parameter

**Theirs:** reasoning depth is a continuous effort knob (`0.0–0.99`) driving a
learned gate over the looped layers.

**Ours:** `--visits` is an integer chosen before training and paid in full for
every token. We measured that the second pass costs ~25–30 % of compute, and the
looped-depth evidence says sampling `R ∈ {2..4}` costs nothing in quality.

**Change:** learn a small gate (per token, or per step) that decides whether
another pass is worth it, and expose an effort parameter that biases its
threshold. Land it on the existing `visits` plumbing, with `KvSharing` deciding
whether later passes reuse the first pass's K/V.

**Acceptance:** at equal tokens, validation loss within noise of fixed-`visits 2`;
measured FLOPs per token 20–30 % lower at the default effort; the gate's decisions
reproducible from a seed.

## R2. Attention-only fine-tuning as the default behavioural change

**Theirs:** the whole product is a fine-tune of 168 tensors out of 1 298.

**Ours:** every behavioural adjustment so far has been a data or prompt change,
because a full run is 16–41 GPU-hours. At 111 M the attention projections are
~9 M of 110.7 M parameters — about **8 % of a full run**.

**Change:** a supported recipe — freeze embeddings, MoE and norms; train
attention projections only. It is the affordable loop for "stop over-checking",
"say I don't know, let me check", "stop re-verifying".

**Acceptance:** a target behaviour improves on the eval while a held-out language
loss moves less than a stated tolerance; the artefact records which tensors were
trainable.

## R3. A small MTP drafter

**Theirs:** a 3-layer drafter shipped beside the model, worth 1.4–1.7× decode.

**Ours:** `speculative.rs` and `block_draft.rs` exist, are tested, and are
**unused**.

**Change:** train a small multi-token-prediction head and use it as the draft in
self-speculative decode. The draft is the model's own next-N heads, so no extra
model is shipped.

**Acceptance:** acceptance rate measured on our own distribution; decode
tokens/s improves with identical outputs at temperature 0.

## R4. Precision by role: harder quantisation for experts, higher for attention

**Theirs:** 4-bit experts with **BF16 attention** — not one precision everywhere.

**Ours:** everything is ternary, including attention.

**Change:** a candidate split — ternary routed experts, attention at f16 or f32 —
because attention is a small fraction of parameters and is where routing
instability shows up.

**Acceptance:** loss at equal tokens improves, *and* the exported artefact's size
is reported beside it. A gain that costs 2× the file size is a trade, not a win,
and must be stated as one.

## R5. Loop the middle, not the whole stack

**Theirs:** layers 1–5 and 18–24 run once; 6–17 run three times.

**Ours:** the whole 2 × 4 block is looped.

**Change:** cheap to test as a configuration — loop a middle subset and run the
first and last block once. Fewer looped parameters, no new kernel.

**Acceptance:** loss at equal tokens; if it holds, the loop gate (R1) has a
smaller surface to learn.

## What does not transfer

| theirs | why not |
|---|---|
| NVFP4/MXFP8 on Blackwell | their speed partly depends on hardware we deliberately do not target; ternary is our budget answer |
| 26 B / 3.4 B active | 30× our parameters; their tuning constants do not port |
| vision encoder | untouched by their fine-tune, and we do not train one |
| 1 M context | a config value we cannot serve; see `context-strategy.md` |
| their published deltas | self-reported, single-run, and agentic suites unmeasured — the case we care about |

## Order

1. **R2** — cheapest, and it changes how we fix behaviour at all
2. **R1** — the largest compute saving available without a new backend
3. **R3** — after a checkpoint worth serving
4. **R5** — a config experiment, run alongside R1
5. **R4** — a measurement, not a commitment

Each row's acceptance test has a number in it. A recipe that cannot move its
number is not adopted, regardless of the source model's published results.
