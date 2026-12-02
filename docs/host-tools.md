# Host tools: what the inference engine may do, and what only the harness may do

FerrisRes has `src/inference/host_tools.rs` with seven tools — `web_fetch`,
`math_eval`, `file_read`, `file_write`, `shell_exec`, `search`,
`code_interpreter`. None are wired. That is fortunate, because three of them
cannot be made safe for an engine that may run on a different host from the
harness, and the useful four need a policy that comes from the harness rather
than the engine.

## The split

| class | tools | verdict |
|---|---|---|
| **state and authority** | `file_read`, `file_write`, `shell_exec` | **remove** — they act on the *harness's* workspace. On a remote engine the workspace root, `env_scrub`, landlock and worktree isolation all stop applying |
| **stateless, read-only** | `web_fetch`, `search`, `math_eval` | **allow**, with the harness's policy supplied per request |
| **sandboxed compute** | `code_interpreter` | only inside a sandbox (`wasm_sandbox.rs` is the honest home); never host exec |
| **harness state** | git, memory, claims, artifacts, evidence | **never in the engine** — these are the authority and the audit trail |

The rule in one line: **the engine may get context; the harness does things.**

## One policy, passed as data

The engine must receive a `HostToolPolicy` derived from the harness's own egress
policy — host allowlist, byte cap, timeout, maximum calls per turn — and must have
**no default policy of its own**. Absent a policy, no host tools.

Two risks follow directly:

1. **Exfiltration.** A remote engine fetching a URL can encode prompt content into
   the path or query string. The allowlist and byte caps come from the harness,
   and the harness must be able to say "no fetch" per request.
2. **Injection.** Fetched content is untrusted. If the engine composes the prompt it
   must apply the **same** observation wrapper and delimiter escaping as
   `observation_trust.rs` (`<observation trust="untrusted">`, `&lt;observation`
   escaping, case-insensitive). Two implementations of that wrapper is how a
   guarantee gets lost, so the requirement is a **conformance test**: the same
   corpus of injection cases through both implementations must produce identical
   output.

## The latency argument only pays with an in-engine loop

Fetching inside the engine saves a round trip **only if the engine continues after
the tool result**:

```
model → tool_call(web_fetch) → [engine fetches, trims, injects] → model continues → answer
```

If the engine returns the call to the harness, a component has been added and
nothing saved. So the real change is an **in-engine tool loop**, which moves the
loop — and with it the per-step control, evidence and refusal semantics.

The compromise, and the only version worth building:

- at most *N* tool calls and *B* bytes per turn, from the policy;
- every call emits an audit record to the harness: tool, args hash, URL, status,
  bytes, sha256, truncation, timing;
- the harness can force **single-pass mode** per request, and disable host tools
  entirely;
- the engine returns the model-visible summary **plus the content hash**, so the
  harness can re-fetch and verify what the model actually saw.

## Why not just do it all in the harness

Because the harness round trip is the expensive part on a local model: a follow-up
turn costs 1.5–3 minutes on `gw`, dominated by prefill. A fetch-and-summarise inside
the engine is a genuine latency win **for context gathering**, and a genuine loss
**for anything that needs evidence**, since the harness would no longer see the raw
observation.

That asymmetry is the design: buffering and summarising is context; writing files
and running shells is action.

## What to do

1. Delete `file_read`, `file_write`, `shell_exec` from `host_tools.rs`. They cannot
   be made safe for a remote engine, and leaving them invites later wiring.
2. Keep `web_fetch`, `search`, `math_eval` behind `HostToolPolicy`, with the
   wrapper conformance test against the 36-case injection set.
3. Route `code_interpreter` through the WASM sandbox or not at all.
4. Measure before committing to the in-engine loop: one turn through the harness
   versus in-engine, with the evidence difference stated.
