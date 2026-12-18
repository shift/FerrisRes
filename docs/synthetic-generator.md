# Hosted synthetic text generator

Status: **implemented, 2026-12-14.** `ferrisres synthetic generate` calls an
OpenAI-compatible chat-completions endpoint to produce **SFT instruction/chat
text and synthetic tool-trace text only**. A hosted text endpoint returns
tokens, not teacher hidden states or top-k logits, so it **cannot produce
distillation data**. The `distill` path is unchanged and remains fail-closed.

This command makes no claims about model quality, training speed-up or eval
delta. Yield and eval delta decide whether generated data is kept
(`self-generated-data.md`).

## Scope

| command | output | hidden-state / KD logits |
|---|---|---|
| `synthetic generate --task sft` | `messages` SFT records in `dataset-formats.md` shape | no |
| `synthetic generate --task tool-trace` | synthetic `messages` + `tools` + `tool_calls` + `tool` results | no |
| `distill` | teacher-logit distillation path (unchanged) | yes, existing fail-closed path |

Tool-trace results are **synthetic text authored by the model**, not observed
executions. They are schema-checked text for SFT; they are not a verifier. Do
not treat them as `verified: true` harness runs.

## Provider configuration

The base URL, API key and model id come only from environment variables or a
local provider JSON file:

| setting | environment variable | config file key |
|---|---|---|
| base URL | `FERRIS_HOSTED_BASE_URL` | `base_url` |
| API key | `FERRIS_HOSTED_API_KEY` | `api_key` |
| model id | `FERRIS_HOSTED_MODEL` | `model` |
| provider class (optional, default `openai-compatible`) | `FERRIS_HOSTED_PROVIDER_CLASS` | `provider_class` |
| config file path | `FERRIS_HOSTED_CONFIG` | — |

Precedence: environment variables override file fields. Without an explicit
`--provider-config` or `FERRIS_HOSTED_CONFIG`, `.ferris-hosted.json` in the
working directory is read when present. `.ferris-hosted.json` and
`ferris-hosted.local.json` are gitignored. There are no `--base-url` or
`--api-key` CLI flags, so credentials do not appear in shell history or process
arguments.

Example local config (gitignored, never committed):

```json
{
  "base_url": "https://your-openai-compatible-host.example/v1",
  "api_key": "…",
  "model": "your-model-id",
  "provider_class": "openai-compatible"
}
```

The endpoint can be any OpenAI-compatible chat-completions service whose terms
permit training on its outputs. Allowlist and terms review are operator
obligations (`model-licensing.md`). The code does not choose a provider default
and does not use a model to decide payment, licence or revocation.

## Generate

```bash
FERRIS_HOSTED_BASE_URL=https://…/v1 \
FERRIS_HOSTED_API_KEY=… \
FERRIS_HOSTED_MODEL=your-model-id \
ferrisres synthetic generate \
  --task sft \
  --input seeds.jsonl \
  --output generated-sft.jsonl \
  --licence cc-by-4.0 \
  --lang en \
  --split train
```

`--licence` is required and fails closed for empty/`unknown`/`unspecified`
values. It records the operator's stated licence or terms for the generated
rows; it is not inferred by the generator. `--timestamp <unix-seconds>` may be
passed for reproducible output; otherwise the current Unix timestamp is used.

### Input seeds

One JSON object per line:

```json
{"id": "p1", "seed": 7, "system": "Be terse.", "prompt": "Explain ownership in Rust."}
```

Accepted fields:

| field | meaning |
|---|---|
| `prompt` | user prompt (or use `instruction` with optional `input`) |
| `instruction`, `input` | instruction seed; `input` is appended to `instruction` |
| `system` | optional system prompt for simple seeds |
| `messages` | full non-assistant-ended seed conversation, alternative to `prompt`/`instruction` |
| `id` | optional stable prompt id (defaults to `line-<n>`) |
| `seed` | optional per-seed integer (defaults to `--seed`) |
| `tools` | tool definitions for `tool-trace` seeds |
| `tool_result`, `tool_results` | optional caller-supplied results used only if the model omits them |

### Output records

Every output line is a normal dataset record accepted by `distill`/`train`
(`dataset-formats.md`), with provenance fields:

```json
{
  "messages": [
    {"role": "user", "content": "Explain ownership in Rust."},
    {"role": "assistant", "content": "…"}
  ],
  "source": "hosted:<model>",
  "licence": "cc-by-4.0",
  "redacted": true,
  "lang": "en",
  "timestamp": 1765756800,
  "split": "train",
  "id": "<deterministic sha256>",
  "content_sha256": "<sha256 of messages/tools/reasoning>",
  "provider_class": "openai-compatible",
  "model": "<model>",
  "prompt_id": "p1",
  "seed": 7,
  "redactions": 0
}
```

`source` is `hosted:<model>`; `id` and `content_sha256` are deterministic
hashes of the canonical content/provenance (excluding the timestamp). Neither
the endpoint URL nor the API key is written to provenance, logs or errors.

### Redaction

Credential-shaped values are redacted before the request is sent and again
before a record is persisted: AWS/GitHub/Slack/Google/Stripe keys, JWTs, bearer
tokens, private-key headers, generic `api_key=…`/`secret_key=…` assignments,
and URLs with embedded credentials. The provider's exact API key and base URL
are also redacted if echoed. If a credential-shaped pattern remains after
redaction, the seed or record is rejected.

### Tool traces

For `--task tool-trace`, the request embeds tool schemas in the system prompt
and asks for one JSON object containing `tool_calls`, `tool_results`,
`assistant`, and optional `reasoning`. The resulting record has the shape
`system → user → assistant(tool_calls) → tool(result) → assistant(answer)` plus
top-level `tools` and optional `reasoning`. Failed parses are rejected and
counted; they are not silently repaired. A rejected response never stops a run,
but auth/config/transport failures do stop the run.

### HTTP behaviour and limits

- Per-request connect/read/write and overall timeout (`--timeout-secs`, default 30).
- Retries with exponential backoff on HTTP 429 and 5xx (`--max-retries`,
  `--retry-base-ms`); `Retry-After` seconds are honoured up to 60 s.
- HTTP 401/403 fails closed immediately with no retry and without echoing the
  key; a rate/auth failure stops generation.
- Request body limit 1 MiB; response body limit 4 MiB; provider config file
  limit 64 KiB; error bodies are bounded and redacted.
- Output is written through a sibling temp file and renamed only on success;
  existing output is refused unless `--overwrite` is passed.

## Validate

```bash
ferrisres synthetic validate \
  --input generated-sft.jsonl \
  --tokenizer artifacts/frs-tokenizer-32k/0.1.0/tokenizer.json \
  --chat-template gemma \
  --json
```

The helper parses each line with the same rules as the training dataset loader,
requires `source`/`licence`/`redacted`, and (with `--tokenizer`) renders each
example with the chosen chat template and reports token counts. It reports
counts and rejected lines; it does not invent quality claims or verify factual
correctness.
