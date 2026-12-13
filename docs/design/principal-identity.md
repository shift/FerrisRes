# Principal identity in the agentic template (v2)

Status: **implemented in the renderer and CLI; server path compiled and unit-tested, not run against a live model.** 2026-12-12.

The agentic chat template used to label the first system message `<plan>`. That
conflated the persona (who the model is) with the goal (what the run is for).
Template v2 separates them: `<system>` carries the agent identity and the
persona, `<user>` carries the principal identity and the request, and `<plan>`
is reserved for plans.

This document is the contract for the Rust renderer in
`src/training/dataset.rs` and for the Python corpus renderer that reads the
same golden fixture.

## Grammar

```
identity := nick "!" roles "@" project
roles    := role ( "+" role )*
role     := "member" | "approver" | "admin" | "service"
nick     := [a-z0-9][a-z0-9._-]*
project  := [a-z0-9][a-z0-9._-]*
```

Examples:

```
alice!member@ferrisres
alice!approver+admin@ferrisres
ferrisres!service@ferrisres
```

Rules:

- The nick and the project are lowercase. An uppercase character, a space, an
  empty component or any character outside `[a-z0-9._-]` is refused by name at
  parse time (`nick` or `project`, with the offending character).
- Roles are one or more of the four names, joined with `+`.
- Parsing accepts any role order, then normalises to the fixed display order
  **member, approver, admin, service**. Rendering is canonical, so
  `alice!admin+approver@ferrisres` renders as
  `alice!approver+admin@ferrisres`.
- A repeated role is refused as a duplicate. Two `admin` tokens are a corpus
  defect, not a second grant.
- An identity with no role, or an unknown role, is refused; the error names the
  bad role (`unknown role \`wizard\``).

The type is `training::dataset::Identity` (re-exported as
`training::Identity`), with `parse`, `render`, `new`, `default_agent`,
accessors and `has_role`. It serialises to and from its rendered string, so a
JSONL line uses the grammar directly:

```json
{"messages": [...],
 "agent": "ferrisres!service@ferrisres",
 "principal": "alice!approver+admin@ferrisres"}
```

`Identity::render` returns the identity alone. A turn that *speaks* uses
`training::speaker_line` (or the same rule) to put the utterance on one line:

```
alice!approver+admin@ferrisres> What is 2+3*4?
```

The `>` and the single space are the utterance delimiter, with IRC semantics:
the identity and what it says are one line. Empty content omits the trailing
space (`ferrisres!service@ferrisres>`). The delimiter is not part of the
identity grammar, so `>` is never accepted inside a JSONL `agent`/`principal`
value.

Both fields are optional so an existing corpus loads, but a missing identity is
a **v2 corpus defect**, not a valid training shape. The renderer does not fail
on it: it emits `<system>`/`<user>` with the persona and content and no identity
line. The corpus gate should report the count.

## The rendered shape

```text
<system>
ferrisres!service@ferrisres> You are FerrisRes. Reply in British English.
</system>
<tool>{"function":{"name":"math_eval","parameters":{"type":"object"}},"type":"function"}</tool>
<user>
alice!approver+admin@ferrisres> What is 2+3*4?
</user>
<step>

<tool_call>
{"arguments":{"expression":"2+3*4"},"name":"math_eval"}
</tool_call>
</step>
<tool_result>
14</tool_result>
<done>
```

- The **first** system message becomes `<system>`, and the agent speaks its
  persona on one line: `identity> persona`.
- Every **later** system message also becomes `<system>`, without an identity
  line.
- If an agent identity is supplied but no system message exists, a `<system>`
  span is emitted with the speaker line `identity>` (no trailing space) rather
  than dropping the identity.
- Every `user` message becomes `<user>`, and the principal speaks its request on
  one line: `identity> content`.
- Each closing tag (`</system>`, `</user>`) is on its own line.
- Assistant turns are unchanged: `<step>`, optional `<reasoning>`, optional
  `<tool_call>` blocks, then content. They never carry an identity line.
- Tool results are unchanged (`<tool_result>`).
- A complete training example ends with `<done>`. An inference prompt
  (`render_chat_prompt_with_identity`) strips it so the model produces the next
  step.

## Why v2 separates `<system>` from `<plan>`

At v1 the first system message rendered as `<plan>`, so the persona text arrived
inside the plan span. Two failures followed:

1. The model could not tell "who I am and how I speak" from "what this run is
   for". A persona was presented as a goal, and a goal would have had to be
   presented as a persona.
2. `<plan>` is a control token for a plan the model may emit and revise. Using
   it for a fixed system block taught the model that plans are dictated rather
   than produced.

v2 gives the two meanings two spans. `<plan>` is left for an actual plan, so a
reader can scan the prompt and see identity, then tools, then the human turn,
then action.

## Role vocabulary is closed

The roles are exactly `member`, `approver`, `admin`, `service`. The vocabulary
is closed because the prompt is not the authority:

- The runtime owns grants, workflows and tool permissions. Naming a role in the
  prompt does not grant anything, and inventing a role in a corpus example
  would teach the model to accept an authority it can never have.
- Four roles are enough to express the register and scope differences the
  training target needs: an ordinary member, a peer who approves, an
  administrator, and a non-human service identity.
- A closed set is checkable. A corpus builder can reject `wizard` at parse time
  instead of discovering at eval time that the model learned a fictional role.

The prompt may say who the speaker is. It never says what they are allowed to
do; that is a runtime decision and is deliberately absent (see below).

## The golden fixture is the train/eval contract

`tests/fixtures/agentic-principal.golden.txt` is one fully rendered example.
The Rust test `golden_principal_fixture_is_the_contract` renders the same input
and asserts byte equality. The Python renderer must produce the same bytes from
the same input; if it does not, the corpus and the runtime disagree about the
contract, which is worse than either one being wrong.

The input, exactly:

```json
{
  "messages": [
    {"role": "system", "content": "You are FerrisRes. Reply in British English."},
    {"role": "user", "content": "What is 2+3*4?"},
    {"role": "assistant", "content": "", "tool_calls": [
      {"name": "math_eval", "arguments": {"expression": "2+3*4"}}
    ]},
    {"role": "tool", "content": "14"}
  ],
  "tools": [
    {"type": "function", "function": {"name": "math_eval", "parameters": {"type": "object"}}}
  ],
  "agent": "ferrisres!service@ferrisres",
  "principal": "alice!admin+approver@ferrisres"
}
```

The fixture is regenerated only for a deliberate template version bump. A
change that alters the bytes is a contract change and must update this document,
the Rust test and the Python renderer together.

## The Python corpus renderer

`scripts/agentic_corpus/generate.py` produces the same shape, because the corpus
must not train one template and evaluate another:

- `render_agentic` mirrors the Rust renderer, including the `<system>`/`<user>`
  speaker lines, the reasoning placement and the compact, key-sorted tool JSON.
  `scripts/agentic_corpus/test_generate.py` renders the golden fixture input and
  asserts byte equality with `tests/fixtures/agentic-principal.golden.txt`.
- Chat records carry `agent: "ferrisres!service@ferrisres"` and a
  `principal: "nick!role@ferrisres"`. The principal is assigned in construction
  order, before the shuffle, from a fixed nick list and the four roles in
  rotation: **member, approver, admin, service**. Two runs produce the same
  identities.
- Authored plan/step text records are wrapped at generation time: `<system>` is
  the agent identity alone (no persona is invented), `<user>` is the principal
  speaking the task, and the authored body follows. Every agentic record
  therefore has exactly one `<system>` and one `<user>`, each with exactly one
  speaker line.
- `<plan>` remains only in the authored body, where it states a goal or plan.
  A persona is never rendered as a `<plan>`.
- Every chat record's persona ends with one short sentence: the model must not
  prefix its own turns with an identity.
- Before writing, the generator verifies the whole corpus: one `<system>` and
  one `<user>` per agentic record, one speaker line in each, no speaker line in
  any `<step>` or `<plan>`, and no control tag outside the frozen block. A
  violation fails the run.

## What the model must never do

- **Never prefix its own turns with an identity.** Only the system and user
  turns carry `nick!roles@project>`. An assistant turn starts with `<step>`
  (or its content) and never with `ferrisres!service@...>`.
- Never treat the identity as a permission. Roles in the prompt describe
  register and scope, not authority.
- Never infer a principal from text when no speaker line is present. A missing
  line is missing data, not an invitation to guess.

There is no post-processor that strips a self-prefix. If the model emits one,
the corpus and the eval are wrong and must be fixed; silently editing the
output would hide the failure.

## Flags

`ferrisres infer`:

- `--principal <nick!roles@project>` — speaks the user turn as
  `identity> prompt`, and supplies the project for the default agent.
- `--agent <nick!roles@project>` — speaks the persona as
  `identity> persona` in the system turn. Defaults to
  `ferrisres!service@<project>` when `--principal` is given.
- With the `--tools` path, both reach the agentic renderer. With a plain or
  templated prompt (`--template chatml`, and so on), the system block starts
  with `identity> persona` and the user block starts with
  `identity> prompt`; neither is silently dropped.
- An invalid identity fails before the model loads, naming the flag.

`ferrisres serve`:

- `--principal` and `--agent` apply to **every** request. There is no
  per-request field.
- The default agent follows the same rule as `infer`.
- A per-request principal is a **native-protocol feature**, not part of the
  OpenAI adapter. This change does not add a fake field to
  `/v1/chat/completions`; until the native protocol lands, serve one principal
  per server process, or run one process per principal.

## Deliberately not done

- **No per-request principal in the OpenAI adapter.** Adding a non-standard
  field would let a client claim an identity the runtime never verified. The
  startup flag is honest about the limitation.
- **No grants in the prompt.** The identity names roles; it does not list tools,
  memory scope or permissions. Those stay in the runtime, per
  `docs/principal-awareness.md`.
- **No identity on assistant turns and no output rewrite.** See above.
- **No cross-principal cache sharing.** The prefix-cache key already includes
  the principal scope, and the agent identity is part of the hashed system
  block, so two identities cannot share a cached prefix.
- **No live-model validation.** The server path is compiled and covered by unit
  tests that assert the rendered prompt; it has not been run against a model in
  this change.
