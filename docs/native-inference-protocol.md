# Native inference protocol

Status: **implemented minimal subset, 2026-12-11.** The design is
`docs/design/native-inference-protocol.md` on `origin/prep/45h-run`; this file
documents what the server actually serves.

The native surface lives under `/native/v1` and reuses the existing
`ApiHandler::chat_completion_stream` generation seam. The OpenAI routes remain
adapters and own no generation logic.

## Routes

All routes require the configured `Authorization: Bearer <key>`, exactly like
`/v1/*`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/native/v1/capabilities` | model, checkpoint, context, tokenizer, MTP, attention mode, feature map |
| `POST` | `/native/v1/respond` | one turn: `sync`, `stream` (SSE) or `async` (202 job) |
| `GET` | `/native/v1/jobs/{id}` | job state |
| `GET` | `/native/v1/jobs/{id}/events` | SSE replay from `Last-Event-ID` |
| `DELETE` | `/native/v1/jobs/{id}` | idempotent cancel |

`/health` stays unauthenticated.

## Capabilities

`GET /native/v1/capabilities` returns:

```json
{
  "protocol": "ferrisres.native.v1",
  "model": "ferrisres",
  "checkpoint": "/models/model.gguf",
  "context_length": 4096,
  "tokenizer_id": "hf:32000",
  "attention_mode": "hybrid",
  "mtp": null,
  "features": {
    "sync": true, "stream": true, "async": true,
    "tool_calls": true, "trace": true,
    "plan": false, "step": false, "tool_result": false,
    "memory": false, "delegate": false, "citations": false,
    "uncertainty": false, "draft": false
  },
  "events": ["session.started", "token", "usage", "done", "error", "heartbeat", "tool_call"]
}
```

A feature is `true` only when the backend can produce the data. The default
handler emits text and tool calls, so everything else is `false`. `mtp` stays
`null` because the `serve` path has no MTP head. Nothing is synthesised by the
server.

## Request

```json
{
  "protocol": "ferrisres.native.v1",
  "project_id": "agentic-loop",
  "session_id": "optional-replay-id",
  "input": {
    "messages": [{"role": "user", "content": "..."}],
    "context": [{"kind": "engram", "ids": ["..."]}]
  },
  "tools": [{"name": "memory_store", "schema": {"type": "object"}}],
  "generation": {"max_tokens": 512, "temperature": 0.2, "top_p": 0.9, "stop": ["</done>"], "seed": 42},
  "features": {"plan": false, "memory": "off", "trace": true},
  "response": {"mode": "stream", "events": ["token", "tool_call", "usage", "done"]},
  "budget": {"max_tokens": 4096}
}
```

- `protocol` is optional and must be `ferrisres.native.v1` when present.
- `response.mode` is `sync` (default), `stream` or `async`.
- `features` accepts `plan`, `delegate`, `citations`, `uncertainty`, `trace`
  and `memory` (`off`, `server`, `client`).
- An unknown feature key, an unknown event name, or a known event the backend
  cannot produce is a `400` with `"code": "unsupported_feature"`. It is never
  silently ignored.
- `generation.mtp_draft_tokens > 0` requires an advertised MTP capability.
- `tools` accepts either the native `{name, schema}` shape or the OpenAI
  `{type, function}` shape.
- `budget.max_tokens` caps `generation.max_tokens`. `budget.max_wall_ms` is
  accepted but not enforced by this implementation.

## Modes

### `sync`

One JSON object:

```json
{
  "protocol": "ferrisres.native.v1",
  "session_id": "sess-...",
  "model": "ferrisres",
  "content": "The answer.",
  "tool_calls": [{"call_id": "call_1", "name": "math_eval", "arguments": {"expression": "2+2"}}],
  "stop_reason": "tool_calls",
  "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
}
```

Tool arguments are parsed JSON when valid, otherwise the raw string.

### `stream`

SSE. Every event carries `seq`, `ts`, `session_id`, `job_id` (`null` here) and
`type`; the SSE `id` is `seq` and the SSE `event` field is the type. The first
event is `session.started`, the last event is terminal `done` (or `error`).

```text
id: 1
event: session.started
data: {"seq":1,"ts":...,"session_id":"sess-1","job_id":null,"type":"session.started","model":"ferrisres",...}

id: 4
event: done
data: {"seq":4,...,"type":"done","stop_reason":"stop","usage":{...}}
```

`response.events` filters optional events; lifecycle events
(`session.started`, `usage`, `done`, `error`) are always emitted.

### `async`

```http
HTTP/1.1 202 Accepted
Location: /native/v1/jobs/01J...
Content-Type: application/json

{"protocol":"ferrisres.native.v1","job_id":"...","events_url":"/native/v1/jobs/.../events","state":"queued"}
```

- Capacity is 16 retained jobs. Over capacity is `429` with `Retry-After: 1`,
  never an unbounded queue.
- `Idempotency-Key` makes a retry return the same job.
- `GET /native/v1/jobs/{id}` reports `queued`, `running`, `completed`,
  `cancelled` or `failed`, plus usage, stop reason and `last_seq`.
- `GET .../events` streams from `Last-Event-ID` (a sequence number) so a
  reconnect does not replay the whole answer.
- `DELETE` cancels. A cancelled job ends with `done` and
  `"stop_reason": "cancelled"`. Repeated `DELETE` is idempotent.
- Finished jobs are retained for 300 s, then evicted; a `GET` returns `410`.
  Unknown ids return `404`.

Cancellation is cooperative: the terminal `done` is written immediately, and
the server stops forwarding backend events, but the in-flight CPU generation
runs to its next sink write because `ApiHandler` has no preemption token.

## Events

| type | payload | produced when |
|---|---|---|
| `session.started` | model, checkpoint, attention mode, tokenizer, MTP | always |
| `token` | `text` | backend text delta |
| `tool_call` | `call_id`, `name`, `arguments` | backend tool calls |
| `usage` | prompt/completion/total tokens | backend finish |
| `done` | `stop_reason`, `usage` | terminal |
| `error` | `code`, `message`, `retryable` | terminal |
| `heartbeat` | `ts` | job event streams when requested |
| `plan` | `plan` | backend `StreamEvent::Native` |
| `step.started` / `step.done` | step data | backend `StreamEvent::Native` |
| `tool_result` | `call_id`, result/error | backend `StreamEvent::Native` |
| `memory` | `op`, entity type, id, project | backend `StreamEvent::Native` |
| `delegate` | capability, model, reason, budget | backend `StreamEvent::Native` |
| `citation` | dataset, revision, doc id, span, verified, text | backend `StreamEvent::Native` |
| `uncertainty` | score, abstain, reason, `calibrated: false` | backend `StreamEvent::Native` |
| `draft` | proposed tokens, accepted | backend `StreamEvent::Native` |

`StreamEvent::Native` is the additive backend seam. A backend that does not
send a variant causes no event; the server never fabricates plan, citation,
memory, delegation, uncertainty or draft data.

## OpenAI adapter equivalence

`/v1/chat/completions` maps to the same backend generation. Native-only events
are dropped by the OpenAI adapter. The handler test
`adapter_equivalence_chat_completions_matches_native_sync` asserts both routes
produce the same content, tool call name/arguments and finish reason.

## Verification

Run:

```sh
cargo test --lib server::
```

The native suite covers capabilities, sync, SSE order/terminal `done`, tool
call events, async 202, live tail, `Last-Event-ID` replay, idempotency, cancel
(idempotent, `done`/`cancelled`), over-capacity `429`, retention `410`,
unsupported feature/event `400`, Bearer auth, and adapter equivalence. Tests
use a fake `ApiHandler`; real CPU-model streaming through these routes is not
covered yet.
