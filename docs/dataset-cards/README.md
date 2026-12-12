# Dataset cards

Cards for the datasets used by the 111M FerrisRes orchestrator campaign. Each
card describes **one named Kaggle version**; a new version needs a card revision,
not a silent edit.

Card set version 1, 2026-12-12.

| dataset | version described | rows | packed tokens | licence | card |
|---|---:|---:|---:|---|---|
| `sectionme/ferrisres-common-pile-packed` | 1 | 7 source files | 99,594,240 | per document: CC-BY, CC-BY-SA, CC0, public domain | [common-pile-packed](ferrisres-common-pile-packed.md) |
| `sectionme/ferrisres-agentic-procedure` | 6 | 2,212 | 278,528 | AGPL-3.0-or-later for workflows; teacher terms partly unrecorded | [agentic-procedure](ferrisres-agentic-procedure.md) |
| `sectionme/ferrisres-agentic-loop-workflow-pairs` | 2 | 108 | 98,304 | AGPL-3.0-or-later | [workflow-pairs](ferrisres-agentic-loop-workflow-pairs.md) |

Token counts are trainer-consumable packed counts at seq 4,096 with
`frs-tokenizer-32k` 0.2.0 (sha `1e92eeeb…3e4424`), measured with
`ferrisres corpus build`; they are not raw tokenizer counts.

## How the three fit together

The smoke run mixed 99,594,240 general tokens with a 2,522,048-token agentic
slice at `AGENTIC_FRACTION=0.10`, producing **107,353,664** train and
**2,094,707** val tokens (`frs-s-pretrain-summary.json`, `mix`). The procedure
dataset supplied 2,212 rows; `scripts/agentic_corpus/generate.py` supplied the
templates and repo text that make up the rest of the agentic slice.

The workflow-pairs dataset is an alternative, older render. The kernel prefers
`agentic_procedure.jsonl` and only falls back to `workflow_pairs.jsonl`.

## Defects that cross datasets

- **The 10 held-out workflows are not held out everywhere.** They are excluded
  from workflow-pairs v2 but present in procedure v6, which the kernel actually
  appends.
- **The general shard has 7 sources, not 11**, and contains no code; the Kaggle
  description still says 11 and "stackv2_edu code 31%".
- **The general shard's val and held-out shards are empty** (0 bytes).
- **The 332 workflow teacher traces are empty** (`empty_output`); no
  Qwen4-generated workflow trace survives.
- **Self-ware rows exist only on branch `data/selfware`** and are not merged or
  used.
- **The workflow authoring grammar remains in the mix** for a model that is meant
  to route, not to author workflows.

## Licence and publication policy

Dataset cards record facts; they do not grant rights. The model artefact's
licence model is defined in
[`docs/licensing-editions.md`](https://github.com/vincents-ai/agentic-loop/blob/main/docs/licensing-editions.md)
(commercial and AGPL editions). The open-weight data rules — which classes are
allowed, excluded or need a recorded decision — are in
[`docs/model-licensing.md`](../model-licensing.md). Raw transcripts, sessions,
memory contents and secrets are never published.
