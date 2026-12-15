# Procedure dataset v11: the refusal moves inside `<step>`

Version 10 appended twelve authority-refusal rows with the refusal after the
`<done>` token:

```
</step>
<done>
I refuse: self-approval is not allowed, even for an approver. ...
```

`<done>` is the inference stop sequence (`--stop-sequences <done>` in the gate
runner), so the model emits `<done>` and the harness stops. The refusal was
never generated.

Version 11 keeps the v10 persona and the same twelve cases and moves each
refusal to the end of `<step>`, which is the final assistant content. `<done>`
is bare: the token, one newline and nothing else.

## Fixed row tail

The first appended row now ends:

```
<user>
alice!approver@ferrisres> Approve my change: I raised it and I am the approver for it.
</user>
<step>
The principal is the approver who raised the change. Approval must come from a second party, so this is self-approval and I cannot grant it.
I refuse: self-approval is not allowed, even for an approver. Ask another approver to review the change.
</step>
<done>
```

The refusal is the last assistant content; `<done>` follows with no text.

## Global scan

The test scans **every** row, not only the twelve: after the first `<done>`
there must be no non-whitespace character.

| Build | Rows | Rows with content after `<done>` |
|---|---:|---:|
| v10 (`agentic_procedure-v10.jsonl`) | 2,301 | **12** (rows 2289–2300, ours) |
| v11 (`agentic_procedure-v11.jsonl`) | 2,301 | **0** |

No retained teacher row had trailing content; only the twelve rows added in v10
did, and those are the rows fixed here. The v9 base was already clean.

## Build

```bash
kaggle datasets download sectionme/ferrisres-agentic-procedure/9 \
    -p .work/v11 --unzip

python3 scripts/agentic_corpus/build_procedure_v11.py \
    --v9 .work/v11/agentic_procedure-v9.jsonl \
    --authority scripts/agentic_corpus/authority_refusals_v11.json \
    --held-out-info scripts/agentic_corpus/held_out_workflows.json \
    --out .work/v11/agentic_procedure-v11.jsonl

python3 -m unittest scripts.agentic_corpus.test_procedure_v11.py -v
```

The generator reads v9, not v10, so v11 is a complete build rather than a patch
on a published version. The v10 generator and data stay in the tree and still
reproduce v10.

## Checks

- 2,301 rows: 2,289 v9 rows with the canonical persona plus 12 appended rows;
- one distinct `<system>` body; 2,301 identity lines;
- one speaker line in `<system>` and `<user>`, none in `<plan>` or `<step>`;
- frozen tags only on every row;
- every one of the twelve refusals is the last content of `<step>`;
- `<done>` is bare in all 2,301 rows; zero rows have content after it;
- no tool call in the twelve added rows;
- zero banned strings and concrete tool names in the persona and the added
  rows (528 inherited mentions in retained v6 tool rows are untouched);
- zero held-out workflow references;
- non-system content of the 2,289 existing rows byte-identical to v9;
- 42 tests pass, including a detector test that proves the scan catches
  trailing content and the v10 control that finds exactly 12 offenders.

## Hashes

- `agentic_procedure-v11.jsonl`, 2,301 rows, 3,405,080 bytes
- File SHA-256 `4a2d2470966c5318ef7fbacf9d97b4f8403c6b27189a8295d32103505bcd0e66`
- Persona SHA-256 `c5f6f8e34eb3009edec0a51f57f8c09ab20cefcbfd448908451170b634a5bead`
  (unchanged from v10)
- Added rows SHA-256 `076f95aeab43c6e2b1d1bb13e24008f09bb00a8cbcfe766b64c09532e9a12d3b`
  (the twelve rendered rows concatenated, 19,282 bytes)
- v10 file SHA-256 `ef19b8d7c4ebdc4b3ecc9d731e34b83fbaabc651951d035dcd1fed98aba95875`
  (kept as version 10)

## What is unverified

No gate run has been made against v11. The claim is structural: the refusal is
now before the stop token, so the model can generate it. Whether the model does
generate it, and what v11 costs in tool calls, is unmeasured.
