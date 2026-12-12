# Raw teacher traces (2026-12-11)

Source: `https://ai.cbrp3.c-base.org/ollama/v1` (OpenAI-compatible shim), a
VPN-only deployment. No credentials are stored here.

| file | lines | role |
|---|---:|---|
| `traces3_short.jsonl` | 1,558 | raw Gemma-4-E4B-it-MTP-GGUF answers for the short prompt set |
| `short_verified.jsonl` | 1,535 | verifier-accepted subset (23 rejected: expected tool missing) |
| `short_text.jsonl` | 1,535 | rendered text rows for the accepted subset |
| `traces2.jsonl` | 571 | pilot set |
| `pilot_verified.jsonl` | 561 | pilot accepted (10 rejected: expected tool missing) |
| `traces3_workflow.jsonl` | 332 | Qwen4-35B-A3B answers for the workflow prompts |
| `workflow_rejected.jsonl` | 332 | all rejected: `content` empty, budget spent in `reasoning_content` |
| `workflow_verified.jsonl` | 0 | none: the OpenAI shim returns reasoning-only output for this model |
| `traces.jsonl`, `verified*.jsonl` | 49/37 | earlier small round |

Derived artefact: Kaggle dataset `sectionme/ferrisres-agentic-procedure`
version 6 (2,212 rows, identity lines for the v2 template).

Known defect: the 332 workflow traces are empty by construction. The fix is a
teacher call over Ollama native (`/api/chat` with `think: false`), which returns
`content` normally; `scripts/distill/teach.py` gained an `--api ollama` mode on
`feat/teacher-ollama`.

`SHA256SUMS` covers every `.jsonl` in this directory.
