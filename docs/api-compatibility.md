# OpenAI API compatibility

`ferrisres serve` exposes an OpenAI-compatible HTTP API implemented with
`axum` + `tokio`. It is intended for agentic-loop clients: chat completions,
tool definitions, token streaming and token usage accounting are supported.

Start a real model:

```sh
ferrisres serve \
  --model-path /models/model.gguf --model-format gguf \
  --config minicpm5-1b --tokenizer tokenizer.json \
  --host 127.0.0.1 --port 8080 \
  --chat-template qwen \
  --stop-sequences '<done>'
```

The default is `qwen` (ChatML), which is correct for external models such as
MiniCPM5-1B. Use `--chat-template agentic` only for models trained with the
Ferris agentic template.

Add `--api-key secret` to require `Authorization: Bearer secret` on `/v1/*`
endpoints. `/health` stays unauthenticated.

## Endpoints

| Method | Path | Notes |
| ------ | ---- | ----- |
| `GET` | `/health` | `{"status":"ok"\|"no_model","model_loaded":bool}` |
| `GET` | `/v1/models` | Lists the served model. |
| `POST` | `/v1/chat/completions` | Streaming and non-streaming. |
| `POST` | `/v1/completions` | Non-streaming only. |
| `POST` | `/v1/embeddings` | Mean-pooled token embeddings, or 501. |

When no model is loaded, `/v1/chat/completions`, `/v1/completions` and
`/v1/embeddings` return `503` with the OpenAI error shape. `/health` and
`/v1/models` still work.

All errors use:

```json
{"error":{"message":"...","type":"invalid_request_error","param":null,"code":null}}
```

## `/v1/chat/completions`

### Supported request fields

| Field | Support |
| ----- | ------- |
| `model` | Echoed in the response (server model is used for `/v1/models`). |
| `messages[].role` | `system`, `user`, `assistant`, `tool`. |
| `messages[].content` | String, `null`, or an array of `{type:"text",text:...}` parts. |
| `messages[].name` | Rendered into the shared `Message`. |
| `messages[].tool_calls` | Rendered into the assistant turn (OpenAI envelope accepted). |
| `messages[].tool_call_id` | Accepted and preserved. |
| `tools` | Rendered as vocab-native `<tool>{...}</tool>` blocks by the agentic template. |
| `tool_choice` | Accepted; tool definitions are always rendered when `tools` is present. |
| `temperature` | Applied by the logit processor. |
| `top_p`, `top_k` | Applied. `top_k=0` disables. |
| `max_tokens` / `max_completion_tokens` | Applied (default 256). |
| `stop` | String or array; resolved with the HF tokenizer. |
| `stream` | Token-by-token SSE deltas. |
| `stream_options.include_usage` | Adds `usage` to the final SSE chunk. |
| `seed` | Deterministic sampling. |
| `n` | Only `1`; larger values return `400`. |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | Applied. |
| `response_format` | Accepted, not enforced. |

### Chat template

The default `--chat-template qwen` renders ChatML (`<|im_start|>...<|im_end|>`),
which is correct for external models such as MiniCPM5-1B. Use
`--chat-template agentic` only for models trained with the Ferris agentic
template; it uses the same renderer as training (`src/training/dataset.rs`):

- first system message → `<system>...identity line + persona...</system>`
- each tool definition → `<tool>{...}</tool>`
- user turn → `<user>...identity line + content...</user>`
- assistant turn → `<step>...</step>`
- tool result → `<tool_result>...</tool_result>`

`--principal` and `--agent` set the identity line for every request; they are
startup settings because the OpenAI adapter has no per-request principal field.
`<plan>` is reserved for plans and is no longer synthesised from the persona in
v2. See `docs/design/principal-identity.md`.

The terminal `<done>` sentinel is stripped from the prompt so the model
generates the next `<step>`. Other templates: `gemma`, `qwen`, `lfm`, `plain`.

### Tool calls

After generation the server parses
`<tool_call>{"name":...,"arguments":...}</tool_call>` (also the OpenAI
`{"type":"function","function":{...}}` envelope) with the shared
`inference::tool_search::parse_tool_call_blocks` helper. Tools are never
executed by the server; the client (agentic-loop) owns execution.

Response shape:

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_...",
        "type": "function",
        "function": {"name": "math_eval", "arguments": "{\"expression\":\"2+2\"}"}
      }]
    },
    "finish_reason": "tool_calls"
  }],
  "usage": {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50}
}
```

`arguments` is always a JSON **string**.

### Streaming

`stream: true` returns `text/event-stream` `chat.completion.chunk` events:
an initial assistant role delta, one delta per accepted token, an optional
`tool_calls` delta, a final delta with `finish_reason`, and
`data: [DONE]`. When `stream_options.include_usage` is true the final chunk
carries `usage`.

## `/v1/completions`

Accepts `model`, `prompt` (string or string array joined with newlines),
`max_tokens`, `temperature`, `top_p`, `top_k`, `stop`, `seed` and penalties.
Returns `text_completion` choices. Raw prompts are not wrapped in a chat
template.

## `/v1/embeddings`

Accepts `input` as a string or array of strings. Embeddings are the mean of
the model's token embedding rows. If the loaded model has no usable embedding
matrix, the endpoint returns `501` with the OpenAI error shape.

## Known gaps

- `n > 1` returns `400`; there is no batched sampling.
- `logprobs` / `top_logprobs` are accepted but not returned.
- `response_format` JSON mode is not enforced.
- `/v1/completions` does not stream.
- Chat `content` as image/audio parts is ignored (only text parts are joined).
- Tool calls are parsed after generation; when a model emits raw
  `<tool_call>` text, streaming suppresses the control tokens and sends the
  structured `tool_calls` delta at the end.
- `stop` tokens that span several decoded tokens are matched on token ids and
  stripped from the final text; already-streamed deltas cannot be recalled.
