# Inference sampling

Status: **implemented in part, 2026-12-06.** This file is the register for the
sampling knobs: what is exposed, and what is deliberately not yet.

## What exists

The sampler is one pipeline, `LogitProcessor` in
`src/inference/logit_processors.rs`, shared by every generator path. It applies,
in this order:

1. penalties (repetition, frequency, presence) over a recent window,
2. temperature,
3. top-k,
4. top-p,
5. sample from the remaining distribution.

Three presets fill the defaults: `greedy` (temperature 0), `creative`
(temperature 0.9, top-k 50, top-p 0.95, repetition 1.1, window 64) and
`precise` (temperature 0.3, top-k 10, top-p 0.9).

## Exposed

`ferrisres infer` flags: `--temperature`, `--top-p`, `--top-k`,
`--repetition-penalty`, `--frequency-penalty`, `--presence-penalty`,
`--repetition-window`, `--stop-sequences`, `--sampling-preset`, `--seed`,
`--max-tokens`, `--template`, `--yarn-scale`.

`ferrisres serve` (OpenAI-compatible) request fields: `temperature`, `top_p`,
`top_k`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `seed`,
`max_tokens`, and `stop` (a string or an array of strings). A request `stop`
overrides the server-wide `--stop-sequences` for that request.

`--stop-sequences` takes a comma-separated list or may be repeated, and defaults
to `<done>` (the agentic-loop terminator). Each string is resolved to token ids
through the tokenizer's special-token map when possible and to a BPE/byte
encoding otherwise; generation stops on the token tail, so no output is decoded
per step. Pass `--stop-sequences ''` to disable the default.

`--sampling-preset` is applied first and any explicit flag overrides it. The
template formats are `chatml`, `llama2`, `mistral`, `alpaca` and `raw`.

## Reproducibility

`--seed <n>` (or `"seed"` in a request) seeds the sampler's `StdRng`.
`LogitProcessor::reset` rewinds to the same seed, so an eval that resets between
turns replays exactly. Without a seed the RNG is seeded from the operating
system. The unit tests `a_seeded_processor_replays_its_stream` and
`reset_rewinds_a_seeded_stream` pin both behaviours.

## Not exposed yet, and what it would take

| item | effort | notes |
|---|---|---|
| Auto-detected chat template | S | `tokenizer.json` carries `chat_template`; we currently require `--template` by hand. |
| `logprobs` / `n > 1` | M | Both need the sampler to return more than one token per step. |
| Penalties on the `serve` path | S | The request fields are parsed, but the completion backend applies them only where it builds a logit config; the chat path still drops `top_k`. |
| `logprobs` / `n > 1` | M | Both need the sampler to return more than one token per step. |
| min-p / typical-p | M | New logit processors, each a dozen lines; must keep the documented order. |
| Mirostat / XTC | M | Stateful samplers; Mirostat tracks surprise across steps, XTC needs the tail distribution. |
| Logit bias | S | Add a per-token bias table applied before penalties; the server can pass it from the request. |
| Grammar / JSON-schema constrained decoding | L | Needs a grammar engine over the vocabulary; the biggest quality win for tool calling. |

## Why the order matters

Penalties before temperature is deliberate: a penalty is a change to the
distribution the model produced, not to a re-scaled copy of it. Top-k before
top-p matches llama.cpp and the OpenAI sampler, so a config tuned for one is
portable to the other. Any new sampler slots into its documented position and
keeps that property.
