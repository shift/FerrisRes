# The 111M model as the agentic-loop orchestrator

Status: **design decision, 2026-12-11.** It changes the 45 h run's attention,
data mix and evaluation. No orchestrator checkpoint exists yet.

## Role

The 111M model is the **core router/planner** for agentic-loop:

- read an issue/task, the relevant repository state and the available tool and
  model catalog;
- emit a plan in the harness's own shapes (`<plan>`, `<step>`, `<delegate>`,
  `<done>`, `<concept>`), choosing a workflow and a model per step;
- ask for retrieval, refuse unsupported requests, and escalate hard work to a
  larger model.

It is **not** the model that writes long workflows or reasons through hard code.
`agentic-loop/docs/harness-model.md` targets a 4B–8B student for that; the 111M
routes to it. Saying this now avoids judging the 111M on a task it cannot do.

## Procedure, not documentation

The doctrine in `docs/harness-model.md` is explicit: the harness model should
learn the **shape** of output — `.workflow` grammar, tool discipline, house
shapes, token economy — and must **not** memorise the documentation. Facts
change every release and must come from retrieval (`knowledge_query`, memory,
skills, the live model catalog). A model that "knows" the docs is confidently
wrong one version later.

This is also why the persona is a prompt plus SFT data, not a weight-level
spelling table.

## The free oracle

The harness already decides correctness without a human label:

```
candidate output -> parser -> validation rules -> tool registry -> keep / discard
```

That is the filter for any training data, and the eval gate for the student.

## Data sources

| source | what it teaches | where |
|---|---|---|
| verified task -> workflow corpus | task to workflow choice and `.workflow` grammar | `agentic-loop` `dataset workflows` (commit `416ab120`, branch `int/latest-2026-11-26`) |
| verified teacher traces | chat, tool calls, workflow drafts, refusals | `scripts/distill/{tasks,teach,verify,to_sft}.py` (commit `90e33545`) |
| eval seeds / gate manifest | the tests the student must pass | `feat/eval-collection` (commit `0c16a7c8`) |
| scenario runner | deterministic task outcomes | `crates/agentic-loop-scenarios` |
| Pile-60k | general language competence | `sectionme/ferrisres-pile-60k` |
| FerrisRes agentic templates | existing plan/step/delegate/refusal shapes | `scripts/agentic_corpus/generate.py` |

Never: raw transcripts, memory contents, secrets, or anything the dataset
publication policy forbids. Derived, redacted pairs only.

The generator is **not on the current agentic-loop branch**
(`int/tools-field-and-knobs`); it is on `int/latest-2026-11-26`. Use a worktree at
that branch to build data.

## Integration gap

`corpus build` accepts one shape: `{"text": ...}`. `to_sft.py` emits
`messages` + `tools` + a Qwen/LFM/Gemma `text` preview. To train on verified
traces, they must be rendered with the FerrisRes **agentic** template
(`<plan>/<step>/<delegate>/<done>`) into `{"text": ...}`. That renderer does not
exist yet; until it does, the run uses the existing template-derived text
records, which teach the shapes but not the verified teacher quality.

## Attention and context

The model needs the whole 4096-token window. The earlier checkpoints used
RiRoPE **BlockLocal block 8**, i.e. an **8-token effective context**, which is
wrong for an orchestrator. The 45 h run therefore uses **full causal attention
at seq 4096**, no RiRoPE, and **starts fresh**: the 5M BlockLocal checkpoint is
refused for this run.

`max_seq` is set from `--seq-len`, so 4096 is also the T4 practical maximum;
full attention at 8192 does not fit 16 GB. Longer inputs are handled by
retrieval and by delegating, not by a larger window.

Cost: full attention is ~29.4 s/step (139 tok/s) versus 12.6 s (324 tok/s) for
BlockLocal 8. At ~130 tok/s planning, 45 h is **~21M tokens single-rank,
~42M two-rank**. That is a procedure-aware base, not a finished model.

## Evaluation gate

CE/perplexity (`eval-native`) is a training curve, not the gate. The gate is
task-level and deterministic:

1. **parse rate** of emitted `.workflow`/plan output;
2. **tool-choice accuracy** against the registry;
3. **model/workflow choice** under stated cost/context constraints;
4. **refusal correctness** on the forbidden prompts;
5. **tokens per solved task**.

Use the scenario runner and the eval seeds; a student that parses less often
than the base is a regression regardless of prose.

## What this means for the 45 h campaign

- Train full attention 4096, fresh, with a domain-heavy mix: verified
  task→workflow and teacher traces at a much higher weight than the 4 % the
  Pile runs used, with Pile retained for language.
- Do not claim orchestration quality from loss alone; run the gate.
- Do not put the live model catalog in the weights; provide it in the system
  prompt/tool schema so it can change without retraining.

## Teacher generation (local, VPN-only, never Kaggle)

A teacher on Kaggle would either run on CPU (too slow) or consume the GPU quota
the student needs, so generation runs on the host that has the endpoint.

Configured and reachable from this host (2026-12-11):

| field | value |
|---|---|
| base URL | `https://ai.cbrp3.c-base.org/ollama/v1` |
| model | `Qwen4-35B-A3B` (also `Gemma-4-E4B-it-MTP-GGUF` for chat) |
| auth | none required by the endpoint; `teach.py` still needs `AGENTIC_LOOP_TEACHER_KEY` set (any non-empty value) |
| access | **VPN/tailnet only** |
| limits | 40 requests/minute, concurrency 2, 1024 output tokens |

```bash
cd <agentic-loop>/scripts/distill
python3 tasks.py --out /tmp/distill/corpus.jsonl
AGENTIC_LOOP_TEACHER_KEY=local python3 teach.py \
  --base-url https://ai.cbrp3.c-base.org/ollama/v1 \
  --input /tmp/distill/corpus.jsonl --out /tmp/distill/traces.jsonl \
  --model-tools Qwen4-35B-A3B --model-chat Qwen4-35B-A3B --concurrency 2
```

Verify with the harness. `--tool-list` is enough for tool/chat/refusal traces;
`workflow` traces need `--agentic-loop <binary>` to parse the candidate. The 64
shipped workflows are already verified separately, so a missing binary does not
block the run.

### Split by output length

A single model is not optimal for both shapes:

- **short traces (tools/chat/refusal) → `Gemma-4-E4B-it-MTP-GGUF`.** It is the
  fast tier and is tool-calling capable; the verifier discards malformed calls,
  so throughput wins.
- **long workflow traces → `Qwen4-35B-A3B`.** A 300–900-token `.workflow` is
  where the stronger model matters, and the parser is the filter.

Run them sequentially; both share the endpoint's 40/min budget. A probe of
`/models` returning 429 while a batch runs is expected; `teach.py` retries with
backoff. Do not run two teacher processes against the same server.

The parser binary is what turns the workflow half from "rejected" into training
data; `verify.py --agentic-loop <path>` enables it.

Upload the verified, rendered text as a private dataset and attach it to the
training kernel. The training session never needs the VPN.
