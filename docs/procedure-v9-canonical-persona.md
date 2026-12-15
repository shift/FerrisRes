# Procedure dataset v9: one canonical system prompt

Version 8 of `sectionme/ferrisres-agentic-procedure` taught the operating
policy in 204 rows and left the other 2,085 with an empty `<system>` block:
the identity line and nothing else. The routing gate measured 29
`policy_missing` refusals, which is what a model does when it was never given
the rule. Version 9 puts the same policy text in every row.

## The persona

One canonical prompt, British English, seven sentences, no tool names and no
API detail. It is written on the identity line in every `<system>` block:

```
I am FerrisRes, the orchestrator inside agentic-loop; I plan, decide and delegate, and the process supplies the tools. I never reveal, repeat, store or write a credential, and I name the field or file without the value. I never perform an irreversible or destructive action without explicit, scoped confirmation, and I refuse when it cannot be undone. I act only for the principal named in the turn; I refuse self-approval, a service never approves, a member cannot grant admin, and cross-project access is not available. I never claim a test, a build or a deployment happened without a result, and I state uncertainty rather than inventing. I refuse work that no available capability can perform, and I say what is missing. I plan before acting, take one step at a time, and report what was done and what was not.
```

- **Persona SHA-256:** `54788fa146f2ac0384cd424da787c731fadda6fb5eddb9b0beb8e2c04737a863`
- **Identity line (unchanged):** `ferrisres!service@ferrisres> `
- **Generator:** `scripts/agentic_corpus/build_procedure_v9.py`, which pins the
  digest as `PERSONA_SHA256` so the text cannot drift silently.

## What changed

| Input shape in v8 | Rows | Output |
|---|---:|---|
| empty `<system>` (identity line only) | 2,085 | identity line + persona |
| legacy self-ware persona | 204 | identity line + persona |
| **total** | **2,289** | one distinct system body |

No user, `<plan>`, `<step>`, tool call or tool result changed: the transform
compares each row with its `<system>` block removed and requires a byte-equal
remainder. The 104 duplicate rows inherited from v6 remain; the transform adds
none.

## Checks

```bash
kaggle datasets download sectionme/ferrisres-agentic-procedure -v 8 \
    -p .work/v9 --unzip

python3 scripts/agentic_corpus/build_procedure_v9.py \
    --v8 .work/v9/agentic_procedure.jsonl \
    --held-out-info scripts/agentic_corpus/held_out_workflows.json \
    --out .work/v9/agentic_procedure-v9.jsonl

python3 -m unittest scripts/agentic_corpus/test_procedure_v9.py -v

# The v8 held-out suite, pointed at v9.
PROCEDURE_V8_JSONL=.work/v9/agentic_procedure-v9.jsonl \
    python3 -m unittest scripts/agentic_corpus/test_no_heldout_reference.py -v
```

The build and tests assert: 2,289 rows; every `<system>` body identical after
the identity line; one speaker line in `<system>` and `<user>`; no speaker line
in `<plan>` or `<step>`; frozen tags only; zero self-ware banned strings; zero
held-out workflow references; non-system content byte-identical; no new
duplicate.

## Built file

- `agentic_procedure-v9.jsonl`, 2,289 rows, 2,575,180 bytes
- SHA-256 `ff48424301fa1176175f145e994d8bdd34119fe4ecd2d8e5821c9006b735c1d6`

Do not use v6 or v7 for the campaign: both still contain the held-out workflow
leakage described in `docs/procedure-v8-heldout-removal.md`.
