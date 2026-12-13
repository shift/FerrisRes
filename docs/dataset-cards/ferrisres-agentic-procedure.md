# Dataset card — `sectionme/ferrisres-agentic-procedure`

Card version 1, 2026-12-12. Describes **version 6** of the dataset
(`currentVersionNumber: 6`, created 2026-12-11T23:43:23Z, 2,212 rows).

## Identity

| field | value |
|---|---|
| Kaggle id | `sectionme/ferrisres-agentic-procedure` |
| title | FerrisRes agentic procedure |
| visibility | private |
| version described | **6**, 2,212 rows |
| file | `agentic_procedure.jsonl`, 1,138,001 bytes |
| file sha256 | `9899952c280e68b2100e7329b5a7b87b2784b9290dd4a4a9b85e3b49b006a83e` |
| rows | 2,212 |
| characters | 1,063,232 |
| packed tokens | **278,528** (68 windows of 4,096) |
| format | one JSON object per line, `{"text": "<rendered agentic template>"}` |

Token count was measured with the prebuilt engine and the pinned tokenizer:

```
ferrisres corpus build --plan <plan.json> --out <out>
```

with a single local source and `frs-tokenizer-32k` 0.2.0
(sha `1e92eeeb…3e4424`), seq 4,096, no cross-document windows. The packer drops
partial windows, so 278,528 is the trainer-consumable count, not a raw
tokenizer count.

## Composition

| rows | contents |
|---:|---|
| 128 | 64 shipped `.workflow` files, each rendered twice: a routing row (`task → workflow name`) and a full-workflow row |
| 549 | verified pilot teacher traces |
| 1,535 | verified short-prompt teacher traces (tools, chat, refusal) |
| **2,212** | total |

2,212 = 128 + 549 + 1,535, the exact row count that
`scripts/agentic_corpus/finish_procedure_v2.py` combines from
`WORKFLOWS`, `pilot_text.jsonl`, `short_text.jsonl` and `workflow_text.jsonl`
(the last of which is empty; see defects).

By shape: 64 rows are routing decisions; 64 are full workflow bodies; 1,150 rows
contain a tool tag (`<tool`, `<tool_call>` or a tool result); 165 rows match a
refusal-language scan (approximate, case-insensitive keyword match). No row is a
raw transcript: teacher output is rendered into the agentic span order, and every
row is a derived training example.

## Source and provenance

- **Workflows:** the 64 shipped `.workflow` files in the agentic-loop repository,
  branch `int/latest-2026-11-26`, commit `416ab120` per
  `docs/orchestrator-model.md`; rendered by
  `scripts/agentic_corpus/render_workflow_pairs.py`.
- **Teachers:** short prompts went to `Gemma-4-E4B-it-MTP-GGUF`; workflow
  prompts went to `Qwen4-35B-A3B`. The endpoint was local over a VPN
  (`https://ai.cbrp3.c-base.org/ollama/v1`), 40 requests/minute, concurrency 2
  (`docs/45h-campaign-status.md`). Traces were verified with
  `scripts/distill/verify.py`; workflow traces also require the parser binary.
- **Rendering:** `scripts/agentic_corpus/render_distill_traces.py`, then combined
  by `finish_procedure_v2.py`.
- **Uploaded:** the kernel/appended file is this dataset's
  `agentic_procedure.jsonl`. The smoke summary records
  `agentic_procedure_records_added: 2212` from
  `/kaggle/input/ferrisres-agentic-procedure/agentic_procedure.jsonl`.

## Licence

- Workflow rows derive from agentic-loop and are **AGPL-3.0-or-later**.
- Teacher output: Gemma 4 is recorded as **Apache-2.0** in `docs/data-plan.md`.
  The licence of `Qwen4-35B-A3B` is **not recorded** in the files read here; it
  must be established before a release that includes its output. No workflow
  traces from Qwen4 survived anyway (all 332 were empty).
- The dataset's Kaggle licence field is `Other (specified in description)`; the
  description names AGPL-3.0-or-later for the workflow source.

## Identity-line transform

Version 6 is the output of `scripts/agentic_corpus/add_identity.py`
(branch `data/procedure-identity`). The transform inserts exactly two identity
lines per row and changes nothing else:

```
<system>
ferrisres!service@ferrisres> <persona>
</system>
<user>
alice!approver+admin@ferrisres> <prompt>
</user>
```

- The agent line is always `ferrisres!service@ferrisres`.
- The principal nick is drawn from `alice`, `bob`, `carol`, `dave`, `erin`,
  `frank`, `grace`, `heidi`; roles are a non-empty subset of `member`,
  `approver`, `admin`, `service`.
- Assignment is deterministic from the SHA-256 digest of the row text, so row
  order does not change who speaks.
- The script validates 2,212 rows, one `<system>` and one `<user>` block per row,
  exactly one speaker line in each, zero speaker lines in `<step>`/`<plan>`, and
  exact reconstruction after the inserted lines are removed.

Version 6's notes say "identity lines added for the v2 template, 2212 rows,
agent ferrisres!service@ferrisres, deterministic principals, no text semantics
changed".

## Exclusions

The intended held-out set is the 10 workflows in
`evals/orchestrator/held-out.json` (`recordings_gc`, `organise_files`,
`conflict_resolution`, `testing`, `stale_build_artifact`, `web_research`,
`sleep_cycle`, `adversarial_review`, `release_gate`, `staged_handoff`).

**They are not excluded from version 6.** All 10 appear as routing targets in the
64 routing rows (verified by extracting `workflow:` targets and intersecting with
`held-out.json`). The workflow-pairs dataset v2 excludes them; this dataset does
not, because it was combined from the pre-exclusion 128-row workflow render.

## Known defects

1. **All 332 workflow teacher traces are empty.** `traces3_workflow.jsonl` has
   332 rows, all with empty output; `workflow_rejected.jsonl` records all 332 with
   reason `empty_output`; `workflow_verified.jsonl` and `workflow_text.jsonl` are
   0 bytes. The long-output teacher produced nothing usable, so no
   workflow-generation trace from Qwen4 is in this dataset.
2. **The 10 held-out workflows are still present** as routing targets (see
   above).
3. **Self-ware rows are not merged.** `scripts/agentic_corpus/selfware.py` exists
   on branch `data/selfware` (commit `14cfc0e`) but is not on `main` and is not in
   this dataset. The model therefore has no self-knowledge rows from that
   generator.
4. **Workflow authoring grammar is still in the mix.** 64 of 2,212 rows are full
   `.workflow` bodies. The 111M model is a router, not the workflow generator;
   these rows teach grammar the model is not intended to emit. They are 2.9% of
   rows, but 64 of only 128 workflow-type rows.
5. **The identity transform is in this dataset only.** The companion
   workflow-pairs v2 file has no `<system>` block and no identity lines.
6. **The campaign status page is stale.** It says "128 rows + 37 verified teacher
   traces" (about 500 KB); version 6 has 2,212 rows and 2,084 teacher traces.
7. **Token share is small.** At 278,528 tokens, this dataset is 11% of the
   agentic slice and about 1% of the 107,353,664-token mixed stream. The 10%
   agentic fraction is not 10% verified procedure data.
8. **The 165 refusal rows are teacher output, but refusal behaviour is
   unmeasured.** Presence of refusal text is not evidence that the model refuses.

## Provenance

- Kaggle API `datasets view` and `datasets list` responses for version 6, read
  2026-12-12.
- Row, character, tag and target counts: direct scan of the downloaded
  `agentic_procedure.jsonl`, 2026-12-12.
- Token count: `ferrisres corpus build` with the 0.2.0 tokenizer, 2026-12-12.
- Local build artefacts: `/tmp/opencode/distill/` (pilot, short and workflow
  trace files), read 2026-12-12.
- `scripts/agentic_corpus/finish_procedure_v2.py`,
  `scripts/agentic_corpus/add_identity.py`, `scripts/agentic_corpus/selfware.py`.
