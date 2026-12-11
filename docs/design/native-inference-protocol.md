# Native FerrisRes inference protocol

Status: **design, 2026-12-11.** No endpoint is implemented by this document.
The OpenAI-compatible `/v1/*` routes remain as adapters.

## Why a native protocol

`/v1/chat/completions` is text in, text/tool-calls out. The FerrisRes models
have inference-level concepts that schema cannot carry:

- the agentic span grammar (`<plan>`, `<step>`, `<delegate>`, `<done>`, `<concept>`);
- retrieval and engram operations as typed events, not opaque tool JSON;
- citations with `(dataset, revision, doc_id, span)` that the server verifies;
- uncertainty / abstention;
- MTP draft and acceptance, so speculative decoding is observable;
- model routing/delegation as a first-class decision;
- long-running jobs with cancel, resume and replay, not just a socket.

None of that should be bolted onto `tool_calls` as a string. One native protocol,
with thin OpenAI and Anthropic adapters at the edge.

## Surface

Base path `/native/v1`. All routes require the existing Bearer token when one is
configured. The project id scopes memory and storage exactly as the runner does.

| method | path | purpose |
|---|---|---|
| `GET` | `/native/v1/capabilities` | model, context, tokenizer, MTP, attention mode, feature flags |
| `POST` | `/native/v1/respond` | one turn: `sync`, `stream` (SSE) or `async` (202 job) |
| `GET` | `/native/v1/jobs/{id}` | job state |
| `GET` | `/native/v1/jobs/{id}/events` | SSE replay from `Last-Event-ID` |
| `DELETE` | `/native/v1/jobs/{id}` | cancel, idempotent |

`Idempotency-Key` on `POST` makes a retry return the same job. An unknown
feature is a named `unsupported_feature` error, never silently ignored.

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
  "tools": [{"name": "memory_store", "schema": {"..."}}],
  "generation": {
    "max_tokens": 512, "temperature": 0.2, "top_p": 0.9,
    "stop": ["</done>"], "seed": 42, "mtp_draft_tokens": 4
  },
  "features": {
    "plan": true, "delegate": true, "citations": true,
    "memory": "server", "uncertainty": true, "trace": true
  },
  "response": {"mode": "stream", "events": ["plan", "step", "tool_call", "token", "citation", "done"]},
  "budget": {"max_tokens": 4096, "max_wall_ms": 120000}
}
```

`response.mode` is `sync`, `stream` or `async`. `features.memory` is `off`,
`server` (the server executes `memory_*` in the project) or `client` (the calls
are returned for the caller to execute).

## Events (SSE)

Every event carries `seq`, `ts`, `session_id`, `job_id` and `type`. The data is
JSON. Names are stable; adding a type is a minor version.

| type | payload |
|---|---|
| `session.started` | model, checkpoint, attention mode, tokenizer |
| `plan` | structured plan text/shape |
| `step.started` | step id, intent |
| `token` | text delta |
| `tool_call` | name, arguments, `call_id` |
| `tool_result` | `call_id`, result or error |
| `memory` | `op` (`store`/`link`), entity type, returned id, project |
| `delegate` | target capability/model, reason, budget |
| `citation` | dataset, revision, doc_id, span, verified |
| `uncertainty` | score, abstain, reason |
| `draft` | MTP proposed tokens, accepted count |
| `usage` | prompt/completion/total tokens, step timings |
| `step.done` | step id, outcome |
| `done` | stop reason, final usage |
| `error` | code, message, retryable |
| `heartbeat` | keep-alive |

The last four are terminal `done`/`error`; a client stops reading there.

## Async semantics

`POST /native/v1/respond` with `mode: "async"` returns:

```
202 Accepted
Location: /native/v1/jobs/01J...
{"job_id": "...", "events_url": "...", "state": "queued"}
```

- The job queue is bounded; over capacity returns `429` with `Retry-After`, not
  an unbounded queue.
- `GET .../events` streams from `Last-Event-ID` so a reconnect does not replay
  the whole answer.
- `DELETE` cancels; a cancelled job emits `done` with `stop_reason: "cancelled"`.
- Jobs are retained for a bounded window and then evicted; the eviction is
  logged and a `GET` returns `410`.
- The same generation code backs `sync`, `stream` and `async`; only the sink
  differs.

## What the server can verify, and what it must not claim

- **Citations**: a `citation` event is `verified: true` only when the quoted span
  is a normalised substring of the cited document at that revision. Otherwise
  the event is `verified: false` and the text is withheld.
- **Memory**: the server executes only the `memory_*` tools it exposes, in the
  request's project; no cross-project writes, no shell.
- **Delegation**: a `delegate` event is a proposal. The server routes only to a
  configured provider; if none, it returns `unsupported_capability`.
- **Uncertainty**: a model-reported score, not a calibrated probability; label
  it as such.

## Adapters

- `POST /v1/chat/completions` maps to native with `mode` from `stream`,
  `events: ["token","tool_call","done"]`, and ignores plan/citation/memory
  events.
- `/v1/completions` is text-only.
- An Anthropic adapter, if added, is the same edge role: messages → native,
  native → its content blocks.

The adapters own no generation logic.

## Implementation seam (current code)

- `src/server/mod.rs`: `serve()` builds the axum router; `chat_completions`
  already uses `StreamEvent` + `Sse` + `UnboundedReceiverStream`.
- `ModelBackend::chat_completion_stream` is the generation seam. The native
  endpoint adds `NativeEvent` variants and one sink; it does not add a second
  generator.
- Job state belongs in the server state (`AppState`), not in the model.
- Tests: `axum` handler tests for sync/stream/async, `Last-Event-ID` replay,
  idempotency, cancel, `429` over capacity, and an adapter equivalence test
  that `chat/completions` produces the same text/tool calls as native.

## Risks

- **Two protocols drift.** The adapters must be tested against the native path,
  and the capability document is the contract.
- **Event schema churn.** Version the protocol (`ferrisres.native.v1`) and keep
  event names additive.
- **Async is a job system.** Retention, cancel, backpressure and idempotency are
  the actual work; a `202` without them is a memory leak.
- **Security.** Project scoping on memory, tool allowlists, and no secrets in
  events. The existing Bearer token is the minimum, not the whole story.
