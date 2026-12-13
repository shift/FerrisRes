# Procedure dataset v12: dedupe and verified workflow traces

Version 12 is a complete build from the published v11 file. It does two
things and changes nothing else:

1. It removes the 104 duplicate extra rows inherited from v6, keeping the
   first occurrence of each identical text.
2. It appends 269 verified workflow-generation traces in the same v2
   envelope as the rest of the corpus.

The v11 persona, the twelve authority-refusal rows, the gate and the kernel
are untouched. The persona is imported from `build_procedure_v11.py` and its
pinned SHA-256 is rechecked by both the generator and the tests.

## Dedupe

The v11 file has 2,301 rows and 2,197 distinct texts. The 104 duplicate
groups are all pairs inside the retained tools/prose block (source indices
605–1,512). Version 12 keeps the first row of each pair and drops the second:

| Shape | Rows |
|---|---:|
| v11 input | 2,301 |
| duplicate extra rows removed | 104 |
| unique v11 rows kept | 2,197 |

No unique row is lost: the set of distinct text hashes before and after the
dedupe is the same, and every removed row is a later occurrence of a text
that appears earlier in the file. Every retained row is byte-identical to
its v11 source, inside and outside `<system>`.

## The workflow traces

The input is `.teacher/workflow_verified.jsonl` from the teacher worktree:
319 verified workflow traces (332 were produced; 13 were rejected for parse
by the teacher's verifier). Each trace is rendered as:

```
<system>
ferrisres!service@ferrisres> <v11 persona>
</system>
<user>
<principal>> <trace prompt>
</user>
<step>
<trace answer>
</step>
<done>
```

The principal is deterministic from the trace id (`workflow-001` →
`alice!member@ferrisres`, and so on through the eight nicks and four roles).
The answer is copied verbatim apart from its single trailing newline. There
is no `<plan>` block in a trace row.

A trace is excluded when the rendered row references one of the ten held-out
workflows, using the same detector v8 uses (workflow id, `Feature:` name or
description). A trace is also excluded when its answer contains a tag the
shipped tokenizer does not freeze. The answer is not edited.

| Exclusion | Traces |
|---|---:|
| held-out workflow reference | 49 |
| non-frozen tag (`@state.<name>` in `workflow-323`) | 1 |
| **added** | **269** |

The 49 held-out exclusions, by workflow:

| Held-out id | Traces |
|---|---:|
| `organise_files` | 6 |
| `adversarial_review` | 5 |
| `conflict_resolution` | 5 |
| `recordings_gc` | 4 |
| `release_gate` | 4 |
| `sleep_cycle` | 5 |
| `staged_handoff` | 5 |
| `stale_build_artifact` | 5 |
| `testing` | 5 |
| `web_research` | 5 |
| **total** | **49** |

## Counts and token estimate

| Family | Rows | Tokens (1 per 4 UTF-8 bytes) |
|---|---:|---:|
| tools/prose | 1,965 | 713,988 |
| recognition | 16 | 6,217 |
| selfware | 204 | 74,374 |
| authority | 12 | 4,824 |
| workflow traces | 269 | 194,661 |
| **v12 total** | **2,466** | **994,064** |

The v11 estimate was 836,254 tokens over 2,301 rows. Dedupe removes 36,851
tokens; the traces add 194,661. The traces are 10.9% of rows and 19.6% of
tokens.

## Routing mix

The routing-decision set is unchanged: the 16 recognition rows are still the
only rows that ask the model to choose a shipped workflow, and they are 0.6%
of v12 tokens. The new rows are workflow-generation rows, not routing rows.
They do materially change the overall family mix: one fifth of the corpus is
now workflow authoring, against none in v11.

## Validation

The build and the 26-test suite assert:

- 2,301 v11 rows in, 104 duplicates removed, 2,197 unique v11 rows kept;
- every retained v11 row byte-identical to its source, inside and outside
  `<system>`;
- 319 traces in, 49 held-out exclusions, 1 non-frozen-tag rejection, 269
  added, 2,466 rows out;
- one distinct `<system>` body, the v11 identity line plus the v11 persona,
  on every row;
- exactly one identity line in `<system>` and one in `<user>`, none in
  `<step>` or `<plan>`;
- no non-whitespace content after the first `<done>` in any row;
- frozen tags only on every row;
- zero held-out workflow references;
- zero duplicate row hashes;
- zero self-ware banned strings in the persona and zero in the trace prompts;
- a deterministic build: two runs produce the same file hash.

The trace answers contain 1,552 occurrences of the self-ware banned strings:
`@workflow`, `Feature:`, `Tools:` and concrete tool names such as
`read_file`. That is the workflow grammar the traces exist to teach, so a
global "zero banned strings" claim is incompatible with adding them. The ban
is enforced where it belongs: on the persona and the prompt. No trace answer
was sanitised.

## Hashes

- v11 input: 2,301 rows, 3,405,080 bytes,
  SHA-256 `4a2d2470966c5318ef7fbacf9d97b4f8403c6b27189a8295d32103505bcd0e66`
- trace input: 319 rows, 592,983 bytes,
  SHA-256 `644488842438e3b3576ea6bc714b2a5d350b71bec177d2d5490a2d7a76afa841`
- persona: SHA-256
  `c5f6f8e34eb3009edec0a51f57f8c09ab20cefcbfd448908451170b634a5bead`
  (unchanged from v11)
- added trace rows: SHA-256 `086ebd0ce9cfc57441c3ac957a0e7ab270c3afb33b251ecb7c7678511c269794`
- v12 file: 2,466 rows, 4,047,036 bytes,
  SHA-256 `0c16a2a1102b784381c505ebf6d782b3cb2a6daa541fa0abf75bd3e3ea72e672`

## Kaggle

Version 12 is published on
`sectionme/ferrisres-agentic-procedure`. `kaggle datasets status` reports
`current_version_number: 12`, `kaggle datasets files` reports
`agentic_procedure.jsonl` at 4,047,036 bytes, and a fresh download of version
12 hashes to `0c16a2a1…`. Version 11 is still downloadable and hashes to
`4a2d2470…`, so the old versions were kept.

## What is unverified

- No gate or eval run has been made against v12. The claims above are
  structural; whether the traces improve workflow generation, and what they
  cost at inference, is unmeasured.
- The 13 traces the teacher's verifier rejected for parse were not available
  to this build; only the 319 verified traces were considered.
- `workflow-002` ("web-research-report") is a semantic near-duplicate of the
  held-out `web_research` workflow, but it does not match a held-out id,
  `Feature:` name or description under the project detector, so it was
  retained. It is a residual leakage risk a human reviewer may choose to
  remove in a later version.
