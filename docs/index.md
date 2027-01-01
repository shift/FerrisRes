# Documentation index

Start here. Current model support is `feature-matrix.md`; measured throughput is
`performance-this-host.md`; the decisions are `adr-index.md`; the vocabulary is
`glossary.md`.

## If you only read three

1. **`feature-matrix.md`** — verified, implemented-unverified, and blocked.
2. **`performance-this-host.md`** — measured prefill/decode with host caveats.
3. **`security.md`** — bind guard, server auth, cluster trust boundary.

## By role

**Operator / user**
`quickstart.md` → `deployment.md` → `security.md` → `troubleshooting.md` →
`hardware-matrix.md`.

**Model developer**
`model-tiers.md` → `hardware-shapes.md` → `molt.md` → `embedding-head.md` →
`tokenizer.md` → `training-runbook.md`.

**Data and licensing**
`source-index.md` → `corpus-manifest.md` → `corpus-builder.md` →
`model-licensing.md` → `provenance-register.md` → `tokenizer.md` →
`text-aligned-kd.md`.

**Evaluator / reviewer**
`eval-plan.md` → `eval-runner.md` → `model-card-template.md` →
`harness-integration.md` → `tool-generalization.md`.

**Release / auditor**
`release-runbook.md` → `model-licensing.md` → `provenance-register.md` →
`reproducibility.md` → `model-safety-card.md`.

**Researcher**
`molt.md` → `hardware-shapes.md` → `model-tiers.md` → `text-aligned-kd.md` →
`tool-generalization.md`.

## By lifecycle

| stage | documents |
|---|---|
| decisions | `adr-index.md`, `status-2026-11.md` |
| shapes | `model-tiers.md`, `hardware-shapes.md`, `hardware-matrix.md`, `molt.md` |
| identity and modes | `model-identity.md`, `persona.md`, `persona-and-principals.md`, `response-modes.md` |
| data | `source-index.md`, `corpus-manifest.md`, `corpus-builder.md`, `dataset-formats.md`, `data-plan.md` |
| tokenizer | `tokenizer.md` |
| training | `training-runbook.md`, `distillation.md`, `text-aligned-kd.md`, `reproducibility.md` |
| runtime | `runtime-caches.md`, `long-running.md`, `subagents.md`, `quantization.md`, `vulkan-gguf.md`, `prefix-cache-gguf.md`, `tool-prefix-cache.md`, `mtp-inference.md`, `feature-matrix.md`, `performance-this-host.md`, `engine-scorecard.md`, `adr-pluggable-engine.md` |
| serving and cluster | `adr-inference-cluster.md`, `inference-cluster-operator-guide.md`, `api-reference.md` |
| evaluation | `eval-plan.md`, `eval-runner.md`, `eval-results.md`, `native-eval.md`, `token-economics.md` |
| release | `release-runbook.md`, `model-card-template.md`, `naming.md`, `model-licensing.md`, `provenance-register.md` |
| safety | `model-safety-card.md`, `security.md`, `security-training.md` |
| operations | `deployment.md`, `troubleshooting.md`, `kaggle-runbook.md`, `hardware-matrix.md`, `supervisor.md` |
| harness fit | `harness-integration.md`, `tool-generalization.md`, `model-catalogue.md` |
| reference | `glossary.md`, `cli-surface.md`, `api-reference.md`, `adr-index.md` |

## Every document, one line

| doc | purpose |
|---|---|
| `Brief.md` | the project brief |
| `TurboQuant_Engine_Specification.md` | the quantisation engine spec |
| `adr-index.md` | FR-001…FR-027: decision, status, owner |
| `adr-inference-cluster.md` | phase-1 cluster: placement, probes, capabilities, security limits |
| `adr-pluggable-engine.md` | engine axes, numerical contract, backend evaluation matrix |
| `api-reference.md` | the Rust module/API reference (older than the CLI surface) |
| `architecture.md` | the engine's structure |
| `cli-surface.md` | commands and flags by branch; release vs planned |
| `corpus-builder.md` | sources → licensed, deduped, tokenised shards |
| `corpus-distribution.md` | parameters against data subjects; tokens per parameter |
| `corpus-manifest.md` | token targets per source family |
| `data-plan.md` | data mix, teacher, distillation plan |
| `synthetic-generator.md` | hosted OpenAI-compatible SFT/tool-trace text generator and validator |
| `data-retention.md` | data classes, deletion, hosted-provider rules |
| `data-source-navigation.md` | where each data type lives, identifiers, licences, access |
| `dataset-formats.md` | sample shapes and chat templates |
| `deployment.md` | how to deploy the harness and model |
| `design-patterns.md` | pattern vocabulary, Rust idioms, anti-ceremony gate |
| `distillation.md` | the teacher→student path |
| `embedding-head.md` | a 768→256 head for an embedding mode |
| `engine-scorecard.md` | measured KV backend rows on MiniCPM5-1B |
| `eval-plan.md` | the suites, metrics and thresholds |
| `eval-results.md` | the Hugging Face `.eval_results/*.yaml` writer |
| `native-eval.md` | held-out CE/perplexity for an `FRTRAIN1` checkpoint on the training forward |
| `eval-runner.md` | the command, record and CI hook |
| `glossary.md` | the vocabulary |
| `guarantees.md` | what the runtime enforces vs what is learned |
| `hardware-matrix.md` | verified vs designed devices |
| `hardware-shapes.md` | shape levers per device bottleneck |
| `harness-integration.md` | tool-result resistance, evidence, protocol |
| `implementation-handoff.md` | delegate-ready task index and stop rules |
| `inference-cluster-operator-guide.md` | running `cluster controller` / `cluster node` |
| `kaggle-readiness.md` | GPU-only smoke vs real-run blockers |
| `kaggle-runbook.md` | notebooks, quota, datasets |
| `learning-theory.md` | child tutor: learning science, hint ladder, integrity |
| `long-running.md` | compaction, handoff, recovery |
| `loop-policy.md` | how the development loop runs |
| `loop-scope-config.md` | which layers loop and how: per-group loop config + per-visit `--loop-schedule` (implemented for inference and training; R5 and R6 CPU proxies done, 111M loss number open) |
| `model-card-template.md` | the required release card |
| `model-catalogue.md` | model lookup and routing, not memorisation |
| `model-identity.md` | artefact identity vs trained purpose |
| `model-licensing.md` | weights/engine/data licences and rules |
| `model-safety-card.md` | what the model is not trusted with |
| `model-tiers.md` | Nano/Small/Base/Large |
| `multi-gpu-training.md` | process-per-GPU local-SGD, flags, exchange sizing, Kaggle 2×T4 |
| `mtp-inference.md` | native MTP speculative decode, metrics, rollback and gaps |
| `molt.md` | Mixture-of-Loops assessment and clean-room rule |
| `../papers_research/layer_loop_research.md` | research survey: which layers loop and how (December 2026 wave, per-visit computation and loop dynamics, MoE load-balancing and speculative-decoding clusters) |
| `naming.md` | ids, versions, artefacts, specialists |
| `performance-this-host.md` | measured prefill/decode/context curve with host caveats |
| `vulkan-gguf.md` | Vulkan GGUF quant kernels, conformance and the measured CPU-vs-GPU matrix |
| `feature-matrix.md` | verified CPU vs Vulkan feature states per model family |
| `persona.md` | the default British English persona, its precedence and limits |
| `persona-and-principals.md` | souls, principals, child rules |
| `prefill-performance.md` | prefill levers and the roofline |
| `prefix-cache-gguf.md` | on-disk prefix KV cache for the dense-Llama GGUF path |
| `principal-awareness.md` | who is in the conversation, and what may never be inferred |
| `provenance-register.md` | third-party licences and clean-room notes |
| `quantization.md` | ternary, NF4, KV precision |
| `quickstart.md` | the shortest path to a running instance |
| `reasoning-and-retention.md` | recall tools, notebook, retention policy |
| `release-runbook.md` | preconditions, artefacts, sign-off |
| `reproducibility.md` | pinned hashes, determinism, run records |
| `research/` | research notes |
| `research/experiment-robustness.md` | anti-benchmaxing protocol: multi-seed, held-out val, budget/shape counterfactuals and process checks before a loop-scope "win" is reported |
| `response-modes.md` | instant/balanced/deliberate |
| `runtime-caches.md` | what to cache and how to invalidate |
| `security-training.md` | secure development and vuln finding as theory + tools |
| `security.md` | network security posture: bind guard, auth, cluster trust |
| `self-generated-data.md` | harness-generated verified trajectories |
| `soul-training.md` | the soul corpus and behaviour |
| `source-index.md` | per-source licence, revision, status |
| `subagents.md` | delegation as a granted capability |
| `supervisor.md` | `ferrisres supervise`: socket ownership, restarts, health, gated upgrade and rollback |
| `tasks/` | one task spec per open piece of work |
| `text-aligned-kd.md` | 151k teacher → 32k student |
| `theory-corpus.md` | which theories are trained, with checks |
| `token-economics.md` | AST tools, tokens per verified change |
| `tokenizer.md` | the 32k code-aware BPE |
| `tool-generalization.md` | tool discovery and cross-harness claims |
| `tool-prefix-cache.md` | canonical leading tool-prefix KV reuse and L1 limits |
| `verify-check.md` | the required `frs/verify` status: run, post, token scope, honesty rule |
| `weight-trial.md` | reversible A/B before a merge: sidecar, probes, shipping rule |
| `weights-usage.md` | which weights a request reads, and the offline edit manifest |
| `training-runbook.md` | corpus → run → resume → export → eval |
| `troubleshooting.md` | symptom → cause → fix |

## What is not here

- The harness's own documentation (agentic-loop) — separate repository.
- The API reference for commands added after 0.2.2 — `cli-surface.md` covers the
  gap until `api-reference.md` is regenerated.
- A generated hardware matrix: `scripts/hardware_matrix.py` turns device and
  benchmark records into the evidence table; the prose stays in
  `hardware-matrix.md`.
