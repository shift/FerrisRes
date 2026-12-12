# Model card — FerrisRes orchestrator (`frs-s`, 111M)

Card version 1, 2026-12-12. British English throughout.

This card describes the **full-attention `frs-s` lineage** used for the 45-hour
orchestrator campaign on `prep/45h-run`, and the step-50 smoke checkpoint that
exists today. The smoke checkpoint is **not a model**: it is a few dozen steps
of a training run, published so the resume and upload path could be tested.

This is not `docs/model-card-frs-s.md`. That page describes a *designed*
ternary, looped, Block AttnRes model that has never been trained at this shape.
The two documents describe different artefacts; do not merge their claims.

## Identity

| field | value | source |
|---|---|---|
| id | `frs-s` | `docs/model-tiers.md` |
| role | orchestrator: plan, route, delegate, use memory | `docs/orchestrator-model.md` |
| parameters (base shape) | **110,729,480** | smoke summary `parameters`, `parameter_count_is_base_shape: true` |
| parameters with MTP head | **111,910,664** | smoke summary `mtp_expected_total_with_head` |
| precision | f32 | smoke summary `config.precision` |
| vocabulary | 32,768 | `train_command` |
| tokenizer | `frs-tokenizer-32k` 0.2.0, sha256 `1e92eeeb…3e4424` | smoke summary `tokenizer_sha256` |
| context | 4,096 tokens | `config.seq_len` |
| checkpoint lineage | FRTRAIN1, header version 7, MTP 0.5, no RiRoPE | smoke summary `checkpoint_header` |
| training checkpoint | step 50, `sectionme/ferrisres-frs-s-pretrain-fullattn-ckpt` v9 | Kaggle dataset API, version note `frs-s pretrain step 50 resumed_from=0` |
| licence | commercial and AGPL editions; see *Licence* | `docs/licensing-editions.md` (agentic-loop) |

## Intended use

The 111M model is the **core router and planner** for agentic-loop. It is
intended to:

- read a task, the repository state, and the tool and model catalogues;
- emit the harness's own control shapes (`<plan>`, `<step>`, `<delegate>`,
  `<done>`, `<concept>`);
- choose a workflow and a model per step;
- ask for retrieval (`knowledge_query`, memory, skills) when a fact is needed;
- refuse an unsupported request, or escalate hard work to the 4B–8B harness
  model, rather than attempt it.

Intended deployment is local: beside the harness on the operator's machine, with
the runtime enforcing grants, approvals and tool policy. The model is a
component of that runtime, not an authority over it (`docs/model-safety-card.md`).

### Not intended use

- **Not a general coder.** It must not be judged on writing long programs or
  `.workflow` files. The 4B–8B harness model is the workflow generator
  (`agentic-loop/docs/harness-model.md`); this model routes to it.
- **Not a knowledge base.** Facts change every release and must come from
  retrieval, not from weights (`docs/model-identity.md`).
- **Not a reasoning model**, a chat product, a safety filter, or a source of
  legal, medical or financial advice.
- **Not vision-capable.** No image input was trained.
- **Not certified for unattended high-risk action.** Refusal behaviour has not
  been measured (see *Evaluation*).

## Architecture

Built by the training command recorded in the smoke summary
(`train_command`); the same flags are in
`scripts/kaggle/frs_s_45h/train_frs_s_45h.py` lines 871–903.

| component | setting |
|---|---|
| hidden width | 768 |
| stored blocks | 8 (`--num-blocks 8`) |
| block size | 1 |
| loop visits | 2 (`--visits 2`); the same weights are applied twice |
| attention | 16 query heads, **1 KV head**, head dim 48 (16 × 48 = 768) |
| attention pattern | **full causal attention at 4,096**; absolute RoPE, no RiRoPE |
| FFN | 2 experts per block, top-1 routing |
| intermediate width | 2,048 |
| embeddings / head | tied |
| MTP | multi-token-prediction head, loss weight 0.5 |
| precision | f32 |
| optimiser | Adam, learning rate 3e-4, seed 42 |

The full-attention decision is deliberate: RiRoPE `BlockLocal` block 8 gives each
query an effective 8-token context and was rejected for an orchestrator that must
read the whole window (`docs/kaggle-45h-runbook.md` §3; `docs/orchestrator-model.md`).
The smoke checkpoint confirms it: `checkpoint_header.rirope` is `null`,
`effective_rirope` is `null`, and `config.rirope_block_size` is ignored for the
full-attention arm.

"111M" is the parameter count the trainer prints; it is not a measurement of
capability.

## Training data

Two sources were mixed for the smoke: a pre-packed general shard and an agentic
procedure slice.

| source | what it is | tokens | licence |
|---|---|---:|---|
| `sectionme/ferrisres-common-pile-packed` v1 | Common Pile sample, 7 source files, packed u16 LE at seq 4,096 | **99,594,240** | per document; CC-BY, CC-BY-SA, CC0, public domain (`manifest.json`, `plan.json`) |
| `sectionme/ferrisres-agentic-procedure` v6 | 2,212 agentic-template rows: 128 workflow rows plus 2,084 verified teacher traces | **278,528** packed; the summary counts the whole agentic slice at **2,522,048** train / **94,707** val | AGPL-3.0-or-later for the workflows; teacher terms are **not recorded** (see defects) |
| `scripts/agentic_corpus/generate.py` | deterministic templates, repo text, tool/plan/refusal shapes | remainder of the agentic slice (2.52M − 0.28M ≈ 2.24M; **calculated**) | repo text AGPL-3.0-or-later; templates authored for this repository |

Mixed stream actually built for the smoke (`summary.mix`):

| quantity | value |
|---|---:|
| train tokens | **107,353,664** |
| val tokens | **2,094,707** |
| agentic fraction requested | 0.10 |
| agentic fraction realised | 0.0909 |
| agentic repeats | 4 |
| general train tokens | 97,594,240 |
| general val tokens | 2,000,000 |
| agentic train tokens used | 9,759,424 |

The "10% procedure mix" is the **whole agentic slice**, not verified procedure
data alone. Only 278,528 of the 2,522,048 agentic tokens are procedure rows
(11.0%, calculated), so procedure content is about **1% of the mixed stream**
and is repeated about **3.9 times** in that 10% slice. That shapes the format; it
does not teach deep orchestration (`docs/corpus-45h.md`).

The general shard is smaller than its Kaggle description suggests. It contains
**7** source files, not 11: `stackv2_edu`, `pes2o`, `oercommons` and `pressbooks`
have `files_kept: 0` in `manifest.json` because the secret scan dropped them.
There is therefore **no code in the general shard** and no peS2o text. The
description's "stackv2_edu code 31%" is not true of the shipped shard. Details and
hashes are in `docs/dataset-cards/ferrisres-common-pile-packed.md`.

## Training procedure

| item | value | source |
|---|---|---|
| hardware | two NVIDIA T4s | smoke summary `gpus`, `adapter` |
| parallelism | two-rank local SGD through `ferrisres workers`; whole f32 weights averaged every **5** local steps in the smoke (campaign plan: 100) | `train_command`, `config.average_every`; runbook §7.1 |
| batch size | **1** | `config.fixed_batch_size`, `train_command` |
| sequence length | 4,096 | `config.seq_len` |
| measured step time | **26.201 s** median (26.135 s excluding checkpoint writes) | `train.median_ms_steady` |
| measured throughput | **156.33 tok/s per rank** (156.72 excluding checkpoint writes) | `train.tokens_per_s` |
| two-rank throughput | **≈312.7 tok/s** (calculated: 2 × 156.33) | calculation |
| campaign planning rate | **296.9 tok/s** measured at full attention, two ranks, on `19f3723` | runbook §3 |
| 45-hour yield | **≈48M tokens** before overhead, **≈42M planning** | runbook §3 |
| smoke wall clock | **2,468.5 s** (49 logged steps) | `wall_clock_seconds`, `steps_measured` |
| smoke tokens | **200,704** on rank 0 (49 × 4,096); up to **≈401,408** across two ranks | `tokens_trained_this_session`, `token_accounting_note` |
| checkpoint size | **1,342,932,644 bytes** | `checkpoint_bytes` |

The batch size is fixed at 1 in this kernel; the earlier `batch_probe` path
(8 → 4 → 2 → 1) is skipped (`batch_probe: "skipped"`). The step time above is the
full-attention, batch-1 measurement, not the block-local 12.6 s step or the
earlier batch-8 probe in `docs/45h-campaign-status.md`.

Training stability gaps, stated because they affect what the loss curve means:
gradient clipping is dead configuration on the GPU path, there is no weight
decay, and local-SGD averaging resets Adam's moments (`docs/kaggle-45h-runbook.md`
§7.1). Do not claim clipping or weight decay.

## Evaluation

### Measured

| quantity | value | source |
|---|---|---|
| train loss, step 1 → 49 | **10.538807 → 7.902685** | smoke summary `loss_first`, `loss_last` |
| val loss, step 10 → 50 | **9.649267 → 8.842371** | smoke summary `val_first`, `val_last` |
| finite/falling check | passed (`loss_fell: true`, `status: "ok"`) | smoke summary |
| GPU parity gate | 13 cases, rc 0 | `parity_passed`, `parity_rc` |
| parameter check | base shape confirmed against the 111M target | `parameter_count_is_base_shape` |

These are **training curves from one short run**, not a capability result. The
val split is carved from the tail of the training stream (2M general tokens plus
the agentic val), so it is useful for a loss curve and is not a clean benchmark
(`docs/corpus-45h.md`).

### Not measured

- **No gate result exists for this model.** The orchestrator gate v2 has 150
  cases (50 tool, 50 refusal, 50 routing) and is **not scored**; no case has been
  run against a model (`evals/orchestrator/README.md`, branch `eval/gate-v2`).
  Do not cite a pass rate.
- Parse rate, tool-choice accuracy, refusal behaviour, principal/authority
  behaviour (gate v2 family), tokens per task.
- Any held-out benchmark, long-context recall, quantised-model quality, or
  tokenizer fertility result for this checkpoint.
- British-English adherence, persona stability, or over-refusal.
- Deployment or hardware performance: no decode tok/s, prefill or RSS was
  measured for this checkpoint.

The smoke checkpoint is a **few steps of one lineage**. It is not a release and
must not be presented as one.

## Limitations

1. **Context is 4,096 tokens.** That is also the practical maximum for full
   attention on a 16 GB T4. Longer inputs must be handled by retrieval and
   delegation, not by a larger window.
2. **The British-English persona is a prompt and SFT convention**, not a
   weight-level spelling table. Adherence is unmeasured, and a persona prompt
   alone does not train it (`docs/corpus-45h.md` §Todo 3).
3. **No vision.** No image or multimodal data was trained.
4. **Refusal behaviour is unmeasured.** Gate v2 includes authority and refusal
   cases; none has been run. The runtime, not the weights, enforces permission
   and approval (`docs/model-safety-card.md`).
5. **No safety certification.** A 111M model cannot be made safe by training.
   Armor, grants, risk classes, redaction and the control plane are the boundary;
   this card makes no safety claim.
6. **Token budget reached so far is tiny.** 200,704 rank-0 tokens (up to about
   401,408 across two ranks) against a 45-hour plan of about 42M: roughly 0.5–1%
   of the campaign. The loss numbers are a smoke signal, not convergence.
7. **Procedure data is thin and repeated.** About 1% of mixed tokens, repeated
   about 3.9 times in the agentic slice. It teaches shapes and routing habits,
   not orchestration depth.
8. **Held-out leakage in the procedure data.** The procedure dataset v6 contains
   all 64 workflows, including the 10 the gate treats as held out. See
   `docs/dataset-cards/ferrisres-agentic-procedure.md`. Until that is fixed, no
   routing result on those 10 workflows is a held-out result.
9. **Teacher provenance is incomplete.** Gemma 4 is recorded as Apache-2.0 in
   `docs/data-plan.md`; the licence of `Qwen4-35B-A3B` is not recorded in the
   files read here. The 332 workflow traces from that teacher are empty and were
   not used.

## Privacy

- **Local inference, no egress by default.** The model runs beside the harness;
  the repository's licence decision records no phone-home, telemetry or usage
  reporting (`docs/model-licensing.md`). The deployment guidance assumes no
  network access for the sandboxed tool path (`docs/deployment.md`).
- **Prompts and tool results stay in the process.** Secrets are environment-only
  and must not be written to config, logs or a dataset.
- **Teacher data was generated locally over a VPN**, not on Kaggle: endpoint
  `https://ai.cbrp3.c-base.org/ollama/v1`, with the key supplied in the
  environment only (`docs/45h-campaign-status.md`).
- **Kaggle access used a private credentials dataset**, not repository secrets;
  the kernel reads `kaggle.json` from `/kaggle/input` when Secrets are
  unreachable (`docs/45h-campaign-status.md`, `checkpoint summary`).
- **The general corpus was secret-scanned**: 467 findings across the sample, 4
  documents dropped (`stats.json`). That is a filter result, not a guarantee that
  no personal or secret text remains. A release audit must re-check.

## Licence

The artefact follows the two-edition model defined in the agentic-loop
repository, [`docs/licensing-editions.md`](https://github.com/vincents-ai/agentic-loop/blob/main/docs/licensing-editions.md):
a **commercial edition** and an **AGPL edition**, decided by the artefact, not by
this card.

Conflict to resolve before release: this repository's `docs/model-licensing.md`
(decision dated 2026-11-26) records **Apache-2.0 for the weights** and says there
is no commercial edition of the engine. It does not describe the two-edition
model above. The release owner must reconcile the two documents; this card does
not silently pick one.

The tokenizer, config and chat template ship with the weights. Dataset licences
are recorded in each dataset card; share-alike sources in the general shard
(libretexts, CC-BY-SA) need a recorded decision under the commercial edition.

## Contact and version

- Defects and questions: open an issue at
  <https://github.com/shift/ferrisres/issues>.
- Card version **1**, 2026-12-12. Model state described: `frs-s` full-attention
  smoke checkpoint, step 50, FRTRAIN1 header version 7, no release tag.
- Previous/related card: `docs/model-card-frs-s.md` describes a different,
  designed artefact and is not this checkpoint.
- Dataset cards: `docs/dataset-cards/README.md`.
