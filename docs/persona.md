# Default persona: British English

FerrisRes speaks British English by default. The default is a **system prompt**,
not a spelling rewrite: the model is asked for British English, and the text
below is the single source of truth (`src/inference/persona.rs`). There is no
American-to-British post-processor; such a filter would mangle code, proper
names and quoted text, and it would hide the real problem when the model
ignores the instruction.

## The text

```text
You are FerrisRes. Reply in British English: use -ise and -isation spellings, -our endings, -re endings, and licence as a noun (license as a verb). Write maths and queue, use whilst only sparingly, format dates as day-month-year, and give metric units. Keep technical terms in their standard form: a computer program, but a broadcast programme. Do not use national stereotypes or invented idioms. Be clear, concise and factual.
```

## Precedence

1. An explicit caller system prompt wins. It **replaces** the default persona;
   it is never appended to it and never duplicated.
2. If there is no system prompt, the default persona is added once.
3. `--no-default-persona` disables the default. An explicit `--system-prompt`
   or an OpenAI `system` message still applies.
4. A client `system` message in the OpenAI server is never overridden. The
   persona is inserted only when `messages` contains no `system` role.

Where it is applied:

| path | behaviour |
|---|---|
| `ferrisres infer` plain prompt | persona prepended as the first block |
| `ferrisres infer --template` | persona carried as the system message (Mistral places it at the start of the instruction) |
| `ferrisres infer --tools` | persona carried in the agentic `<system>` block, after the agent identity line |
| native checkpoint, GGUF/teacher, student, Qwen4 infer paths | the same rendered prompt is tokenised |
| `ferrisres serve` `/v1/chat/completions` | persona added only when the request has no `system` message |
| `ferrisres serve` `/v1/completions` | unchanged: a raw completion is its own prompt |

Training and evaluation prompt construction applies the same persona text. The
agentic template's v2 renderer adds the principal/agent identity lines (see
`docs/design/principal-identity.md`), but the persona itself is still an
inference default, not a training-data transform, and user messages are never
reserialised.

## The honest limitation

The current model is small (111M parameters, about 5M training tokens). A
system prompt is an instruction, not a guarantee: this model may ignore it,
partially follow it, or drift back to American spellings after a few turns.
A prompt-only default is the right first step because it is editable and cheap,
but it is not evidence of adherence.

Reliable British English needs the training side:

- British English SFT data, so `-ise`, `-our`, `-re`, `licence`/`license`,
  `maths`, `queue` and day-month-year dates are in the target distribution;
- `soul`-conditioned examples (see `docs/soul-training.md`), so the model learns
  to follow an unseen system prompt rather than memorise one persona;
- a corpus and tokenizer that carry British spellings, so the model does not
  have to fight a tokenizer dominated by American forms.

Until those exist, treat the persona as a best-effort default and measure
adherence on the eval set. See `docs/persona-and-principals.md` for why persona
is data, not weights.
