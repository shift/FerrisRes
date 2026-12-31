# Roadmap

How to read this: every item carries one of three labels.

- **Verified** — a command was run and the result recorded. The command is named.
- **Implemented** — code exists and compiles, but no run has demonstrated the behaviour.
- **Designed** — a written intention, no code.

A green compile is not a passing check, and a kernel that "completed" is not a trained model.

## Core principles

Design constraints, not milestones. They explain why the items below are
ordered the way they are.

1. **Inference is mostly memory movement.** Optimise residency and bytes
   before FLOPs; a kernel that reads less usually wins.
2. **Exactness is a feature.** Every faster path is proven against an exact
   reference path before it can be trusted.
3. **Measure, or it did not happen.** A number taken under load is fiction;
   one clean run beats ten plausible ones.
4. **Attention is retrieval; weights are memory.** Recalling from context is
   not learning; only parameter updates are.
5. **Time is part of meaning.** A model's cutoff is an axis, not a footnote:
   BM is "possibly known", AM is "expected unknown".
6. **Uncertainty is first-class.** Every output carries its status:
   verified, implemented, designed, measured, estimated.
7. **Recurrence is compute allocation.** Loop visits buy thinking at a cost
   and converge to a fixed point; more passes stop helping.
8. **Human scale, plastic by design.** A small model that learns and
   consolidates what it needs beats a huge one that is mediocre at everything;
   generality comes from the learning loop, not the parameter count. See
   [`learning-at-human-scale.md`](learning-at-human-scale.md).

## Where we are (2026-11-29)

| fact | value | label |
|---|---|---|
| library tests, integration branch | 1 707 passed, 0 failed | Verified (`cargo test --lib`) |
| GPU vs CPU parity, tiny model, 841 steps | 6.471261 vs 6.477065 final loss | Verified |
| ternary training, 111M-class shape | 1 039 / 20 284 steps, loss 10.613686 → 7.458887 | Verified — **dense approximation: no visits, no experts** |
| per-layer zero-fraction, ternary | 0.2593–0.2626 | Verified |
| looped depth + top-1 MoE, CPU | 1 707 tests; 20-step run loss 5.73 → 0.51 | Verified |
| documented Small parameter count | 110 729 480 (tied head) | Verified (unit test) |
| GPU support for visits / experts / tied head | accepts `--visits 10 --experts 2 --tie-embeddings` | **Verified** (M0 gate 1, local Vulkan run, no Unsupported) |
| ternary artefact export | refuses looped/MoE/tied checkpoints | **Implemented** — PR #264 export; PR #268 proves loadability (`ternary_export_round_trips_and_loads`, logit cosine 0.77) |
| master-free training | adapter ~4.6 % worse, discrete 0.72 nats worse (3 seeds, tiny) | Verified on tiny config only |
| corpus | 81.8 M-token-scale plan; measured gaps in the Pile source | In progress |

## M0 — make the real shape runnable (blocking everything)

Entry: looped + MoE answer on CPU (done). Exit gates, all measured:

1. `--device gpu` accepts `--visits 10 --experts 2 --tie-embeddings` with no `Unsupported`;
   **Verified** — local run on Intel HD 530 (Vulkan): `ferrisres train --device gpu --visits 10 --experts 2 --tie-embeddings ...` completed 1 step, loss 5.779933, no `Unsupported`.
2. **CPU/GPU parity** for that shape: forward loss and gradients within a stated tolerance,
   with the observed max delta reported; **Verified** — ignored parity test
   `looped_moe_tied_matches_cpu_forward_and_gradients` passes: logits max_abs 7.26e-4 (<1e-3),
   loss diff 5.4e-5 (<1e-4), all gradients relative L2 <1e-2. Visits=10 (checkpointing path)
   measured: logits max_abs 7.263e-4, loss cpu 3.903903 vs gpu 3.903849, gradients relative
   L2 within 1e-2 (worst abs 0.01185 on embed, accumulated over 10 visits).
3. a ≤20-minute Kaggle run at `hidden 768, stored 8, experts 2` with **sampled visits**
   `R∈{2..10}` producing a falling loss, zero-fraction ~0.25, and gate statistics that do not
   collapse (arXiv:2611.29704, arXiv:2610.00673). **Verified** — Kaggle T4 run
   `sectionme/ferrisres-looped-moe-111m-smoke` v4 (2026-12-25, main @ c7771ad0): `--device gpu`
   on Tesla T4, `--visits 10 --visit-sample-min 2 --visit-sample-max 10 --experts 2
   --tie-embeddings --precision ternary`. Parity rc=0 (logits max_abs 3.040e-6, loss
   cpu=gpu=4.097006, worst gradient rel 6.559e-4 on layer1.router). Visit sampling exercised
   all of R∈{2..10} across 116 steps (e.g. step 1 visits=7, step 2 visits=8, step 3 visits=9).
   MoE gate did not collapse: expert_frac stayed ~0.46–0.54 per router (e.g. step 1
   S0.L0.router 0.477/0.523, S7.L7.router 0.528/0.472), gate_prob_mean=1.0000. Loss fell
   10.511726 → 8.099600 over 116 steps (~86–173 tok/s, 5.9–18.5 s/step incl. 10 s checkpoints).
   Run ended at step 116/1142 on the 30-min Kaggle wall clock (export rc=0), not a crash.

Anything that says "documented limitation" in place of 1–3 is not a milestone.

## M1 — a real `frs-s` checkpoint

1. **Export** a ternary artefact: ternary weights + scales + embedding/head, no f32 latent,
   ~36 MB, loadable by `infer`. **Implemented** — PR #264 adds `export_checkpoint_ternary`,
   `GgmlType::Ternary` (type id 31), and `--quant ternary` CLI flag. Format: f32 scale per
   128-element group + 32 packed bytes (2-bit codes). Target size ~31.5 MB for 111M model.
   PR #268 proves the artefact loads via `load_gguf_model` (test
   `ternary_export_round_trips_and_loads`, logit cosine 0.77 vs the safetensors reference).
   Still to demonstrate: the ~36 MB budget at 111M scale and looped/MoE inference.
2. **Shrink training state**: latent in bf16, 8-bit optimiser state → checkpoint ~250 MB
   instead of 1.51 GB. **Implemented** — PR #271 adds bf16 latent storage (`--latent-bf16`,
   FRTRAIN1 v9, halves latent bytes); PR #272 adds 8-bit blockwise Adam state
   (`--adam-int8`, per-256-block f32 scale). Combined shrink verified locally:
   111M-class test checkpoint 1.58 MB → 0.78 MB. Resume-to-same-loss verified.
3. **Train to the plan**: 20 284 steps with resume across the 9 h session limit; record steps,
   tokens/s, loss, zero-fraction, and the wall clock.
4. **Gate**: the exported artefact answers a fixed prompt set coherently enough to beat
   random-init at the same config; the checkpoint resumes to the same loss. **Evaluated
   2026-12-31 on the final step-17523 checkpoint** — export, size, load, resume, and held-out
   NLL vs random-init pass; fixed-prompt greedy outputs are degenerate repetition, so the
   coherence sub-gate remains unmet. See [`frs-s-downstream-gates.md`](frs-s-downstream-gates.md).

## M2 — speed

1. Attribute the 28.2 s/step with a per-phase breakdown (forward, backward, optimizer,
   refresh, upload) — **before** optimising.
2. `--ternary-refresh-every N` (default 10) and no redundant per-step weight upload.
3. Device-side quantise only if 1–2 are insufficient.
4. Fix the two 8k blockers: 1-D dispatch grid over 65 535 (`rmsnorm_no_scale_fwd`) and the
   256/128 MiB `device_limits()` defaults.
5. Gate: measured s/step at the real shape, before vs after, on the same checkpoint.
   **Measured 2026-12-31** — release binary, final step-17523 checkpoint, same real model
   shape at seq 2048 on the local HD 530: row attention 211.971 s/step → tiled attention
   80.192 s/step (**2.64×**) at identical loss; see
   [`frs-s-downstream-gates.md`](frs-s-downstream-gates.md). The same-checkpoint seq-4096
   T4 measurement is still open (local seq 4096 lost the device; quota exhausted).

## M3 — numerics

1. Checked CALM arithmetic (overflow and division-by-zero become errors, not values).
2. Activation-aware group scales (AWQ-lite) as a fourth arm of the master-free experiment.
   **Implemented** — PR #278 adds `TernaryTensor::quantise_with_saliency(values, saliency, config, alpha)`.
   Per-group scale rescaled by saliency ratio raised to alpha (0.0 reproduces abs-mean).
   Design: `docs/awq-lite-design.md`. Export wiring and calibration are implemented:
   `F32Model` calibration collects per-input-channel mean-absolute activations
   (`calibrate_activation_saliency`), `export --quant ternary --awq-alpha A
   --calibration-data <u16 shard>` writes AWQ-scaled scales
   (`export_checkpoint_ternary_with_awq`), and `awq_ternary_export_uses_calibration_and_loads`
   verifies the artefact loads. A real-checkpoint quality comparison remains for the M3.4 gate.
3. Decide master-free: adopt `adapter` if the rank sweep closes the 4.6 % gap at hidden ≥ 256;
   otherwise keep the latent and never ship it.
4. Gate: `docs/numerics.md` updated with measured numbers, not bounds.

## M4 — corpus and evaluation

1. Build the twelve slices in `docs/corpus-distribution.md` (measured gaps: tool calls 0 %,
   Rust in 5 of 35 k documents, error traces 0.1 %).
2. Generate every slice through the harness, so training bytes equal inference bytes.
3. Benchmark both arms (bare and harness) with `failure_class` recorded; EHTLE for contract
   behaviour, kept as a separate instrument.
4. Gate: per-category counts, not an aggregate score; a delta below 5 tasks per category is
   not reported as a delta.

## M5 — deployment

1. Measure L3 residency on the actual i5: peak vs sustained tokens/s, not the calculated 163.
2. Pi 5: the Nano sibling, direct-kernel boot, USB.
3. Telegram frontend on the free-first ladder (local → configured hosted endpoint → OpenRouter free).

## M6 — research options (not on the critical path)

| option | why it is deferred | what would promote it |
|---|---|---|
| **Engram / conditional memory** (arXiv:2601.07372) | third novel axis; evidence at 5.7–27 B; ~1 KB/token at 8 layers | the one-layer, 2-bit ablation in `docs/conditional-memory.md` beating baseline beyond seed noise |
| **CRT / Ozaki exact matmul** (arXiv:2609.37693) | does not address our bottleneck (host-side refresh); ~2–3× net on a T4 | a requirement for provable exactness in CALM |
| **2:4 sparse ternary** | one lever at a time; ternary is not yet proven | ternary at the target quality, then sparsity measured against it |

## What we will not do

- Train a 3B+ model: ~2 tok/s at 6.3 GB/s, and 2 B tokens is 20+ weeks of free quota.
- Pad the corpus with archival prose: 42.8 % of the current text is already stale facts.
- Ship an unverified chain-of-thought corpus: it makes a model sound better and measure worse.
- Call a dense stack "111M Small", or a completed kernel "trained".

## Open risks

| risk | mitigation |
|---|---|
| looped/MoE GPU path never reaches CPU parity | parity gate before any long run |
| 111M cannot be trained inside the quota at current speed | M2 before M1's long run |
| master-free training does not scale | keep latent, ship ternary only |
| export of looped/MoE artefacts stays unimplemented | M1.1 is a gate, not an afterthought |
| corpus slices drift from the harness format | generate through the harness |

## Where we are (2026-12-19)

| fact | value | label |
|---|---|---|
| alpha releases | `v0.3.0-alpha.1`, `.2`, `.3` published (tag-driven CI, 5 platform binaries each) | Verified (GitHub Actions release run) |
| integration PRs merged | 19 (#170–#191 range) | Verified (GitHub) |
| branch inventory | ~140 branches triaged: 83 dead deleted, 73 subsumed by main, 26 with unique content | Verified (`/tmp` triage report, this session) |
| new attention features | MLA/GHLAT, attention-residual, value-residual, GTA, hyper-connection skips | Implemented (unit/config tests; no training run yet) |
| corpus prep | publication-year and OCR filters, hyphenation repair, hard-wrap unwrap, NFC, seeded MinHash/LSH dedupe | Implemented (`cargo test --lib corpus`: 85 passed) |
| code-aware tokenizer | `--pre-tokenizer code`, `--digits-split`, `--indent-tokens` | Implemented (`cargo test --lib tokenizer`: 38 passed) |
| BlockAttnRes + MLA | latent KV in the block path | In flight (`feat/block-attnres-mla`) |
| expandable experts | key-augmented router, expansion plan | In flight (`feat/expandable-experts`) |
| expert packaging | `ferrisres.expert.v1` artefact | In flight (`feat/expert-packaging`) |
| Co-LMLM | continuous-query retrieval + copy prototype | In flight (`feat/co-lmlm`) |
| SRFT KV rotation | Hadamard rotation + Gaussian Lloyd–Max in the KV cache | In flight (`feat/turboquant-srft`) |

## Queued: context and memory

| item | state | label |
|---|---|---|
| wire `circular_kv` into the generators (zero-copy StreamingLLM eviction) | designed in `src/inference/circular_kv.rs`; compaction copy is the current path | Designed |
| O(blocks) memory in the BlockAttnRes path (token KV only for the current block) | needs `feat/block-attnres-mla` first | Designed |
| 1M-context validation | KV math fits at 111M with 8-bit KV (~0.8 GiB); needs YaRN quality eval, buffer-limit checks and prefill timing | Designed |
| MoBA-style top-k block selection | arXiv:2502.13189; could make inter-block attention sparse | Designed |
| SRFT/2-bit KV default | arXiv:2611.29092; implement, measure PPL, then decide | In progress |

## Queued: CPU/GPU parity

| gap | side | label |
|---|---|---|
| MoE expert weight upload | GPU training path | Implemented, not wired (`upload.rs` TODO) |
| cached decode for linear/hybrid attention | CPU refuses `Hybrid3To1` | Implemented, refuses on CPU |
| sparse ternary matmul dispatch | GPU forward path | Kernel exists, not dispatched |
| GPU RoPE in the model-mapper path | GPU | TODO |
| GQA + RoPE + sliding window | one CPU path | TODO |
| ternary inference for linear-attention state | CPU | Refuses |

## Queued: expert system

| item | label |
|---|---|
| collision checks (index/name/key/gate-row) at merge time | Designed (`docs/design/expandable-experts.md`) |
| dynamic expert count from the registry, not config | Designed |
| mmap expert storage + VRAM hot-set residency | Designed |
| optional n-gram table sidecar per expert | Designed (`docs/design/expert-packaging.md`) |

## Queued: data and tokenizer

| item | label |
|---|---|
| build the EN/DE corpus with the new filters | Designed (plan format documented) |
| annealing upsample of clean prose in the last 10–20% of training | Designed |
| 32k vs 64k–100k vocabulary decision for a from-scratch bilingual+code model | Designed |

## Queued: training validation and precision

| item | label |
|---|---|
| train with the new attention features (attention/value residual, GTA, hyper-connections) and compare PPL against the plain stack | Implemented, not run |
| native FP8 / INT8 training and inference flags (`precision: fp8`, kernel routing with BF16 fallback) | Designed |
| quantized compute end to end: GPU upload without f32 expansion, f32-fallback GGUF loader retired | Partially implemented |
| n-gram speculative verify depth adapted by acceptance on MoE (expert-union cost, arXiv:2611.29092 §IV-D) | Designed |

## Queued: safety and session isolation

| item | label |
|---|---|
| Landlock + seccomp sandbox around the runtime (read-only worktree, /dev/null-style grants only) | Partially implemented (`security/` modules exist) |
| red/green verification states for shell-command gates | Designed |
| memory store that keeps several checkpoint versions under one task entity without replacing it | Designed |
| data-cursor isolation so copies never clobber another session's uncommitted files | Designed |
| tool-use support in the prompt/chat-template chain | Designed (chat templates exist) |

## Queued: branch queue

25 local branches still carry unique content (list: `git branch`; triage report
from 2026-12-18). `chore/rustfmt-all` is deliberately last because a repo-wide
reformat conflicts with everything. `feat/mlat-implementation` and
`session/artifacts-20261218` are duplicates of already-merged work and should
be deleted, not merged.

## Queued: looped-depth research (extending existing models)

The engine already has the loop substrate (`visits`, per-visit KV sharing
modes, BlockAttnRes, MLA). December 2026 literature to act on:

| paper | idea | fit |
|---|---|---|
| arXiv:2612.23966 | loop **conversion** of pretrained models, where depth saturates | validates convert+loop+finetune |
| arXiv:2612.26865 | distil a looped teacher into an untied feed-forward student | fallback if loop conversion degrades |
| arXiv:2611.36567 (Loo-P) | visit-wise / module-wise residual coefficients, HP transfer across recurrence | maps onto our per-visit design |
| arXiv:2611.37814 (RLD) | recurrent-depth modulator, residual rectifier, update clipping (<5M params) | fixes overthinking beyond trained depth |
| arXiv:2612.24497 (HelixLoop) | loop transition blocks at pass exits, built on Attention Residuals | we have the attention-residual piece |
| arXiv:2612.07005 (CED-Loop) | global KV + local windows, KV invariant to loop count | close to `FirstVisitShared` |
| arXiv:2612.17080 (LoopExit) | early-exit prefill with cache sharing | generator-side win |
| arXiv:2612.15467 (MixLoop) | mixed-depth serving with per-depth LoRA | per-request compute budgets |
| arXiv:2612.11533 (LoopMax) | speculative decoding specialized for loops | n-gram spec path |
| arXiv:2612.03418 (LoopD), arXiv:2611.40037 (LoopAhead) | diffusion drafting / foresight-guided spec | n-gram spec path |

**Next spike (`feat/loop-conversion`):** add a `convert` path GGUF/safetensors →
native checkpoint with `--visits N`, fine-tune briefly, and measure PPL recovery;
then trial Loo-P coefficients and the RLD modulator as the two training-side
upgrades. Entry gate: the conversion round-trips a small external model and the
looped fine-tune recovers most of the baseline PPL.

**Follow-up: loop scope.** Only some layers are good loop candidates (ends run
once, middle loops — see `papers_research/layer_loop_research.md` and R5 in
`docs/looped-model-recipes.md`). The config that expresses this — per-group
layer ranges with per-group visit count, KV mode and step embedding — is
designed and implemented in `docs/loop-scope-config.md` (`convert --loop-range`
and `train --loop-range` both land, with gradient/parity/learning tests). What
remains R5's definitive loss acceptance on the 111M smoke run. A CPU-scale proxy
(16M params, 25k tokens, 3 arms) is done: middle-only looping holds vs whole-stack
(6.98 vs 7.03, no-loop 6.90), but the looped arms were still descending at the cut,
so the 111M run is still the acceptance test.

## Queued: external experts as swappable competence sockets

Train the Ferris model with one or more frozen external models registered as
MoE experts (`feat/external-expert`): the external model supplies general
competence while our layers, router and the small in/out adapters learn when to
delegate and how to integrate the answer. Because only the adapters bridge the
backend, the inner model can be swapped later while every Ferris-format
parameter stays - at the cost of a short adapter re-calibration (or per-backend
adapter sets keyed by the backend fingerprint).

Open points: router-collapse regulariser (load balance / routing entropy),
per-request caching of external calls, adapter provenance per backend.

## Queued: in-weights CPU (`feat/in-weights-cpu`)

Compile a tiny RISC-V core into a few transformer layers on top of the hybrid
linear-attention model, using the linear-attention state as RAM (one-hot key
writes a row, one-hot query reads it back), boot a small firmware and check
execution against a reference interpreter. Weights are *compiled*, not
learned, so the experiment is cheap: freeze the language model and validate
the machine.

Reference implementation: [Qwenputer](https://github.com/divagr18/qwenputer)
(Qwen3.5-4B with an exact RV32IM CPU in its weights, Gated DeltaNet state as
RAM, C/MicroPython firmware, riscv-tests passing; follow-ups QwenFX,
QwenPU, in-weight filesystem). Our engine already has the ingredients:
hybrid constant-state attention (`Hybrid3To1`), per-visit state and looped
depth (`visits`).

Entry gate: a compiled 4-bit ALU + register file in 1–2 layers executes a
toy program and matches a reference interpreter on all instructions.

## Queued: WASM as the model's substrate

Two distinct uses of WebAssembly, both enabled by the `wasmi` interpreter
already in the engine (`src/inference/wasm_sandbox.rs`):

### A. WASM as the action and validation space (tool path)
The model edits code as a tree-sitter AST patch; the engine applies it,
lowers the result to a WASM module, `wasmi` validates the module (WASM's type
system rejects malformed code before execution), and the sandbox runs it
against tests. Every edit is compiler-checked and executed before acceptance.
Needs: an AST-edit tool, and a source -> WASM step (`rustc --target
wasm32-wasip1` or a small lowering for a toy language).

### B. WASM as the ISA compiled into the weights (`feat/in-weights-wasm`)
Compile a tiny WASM subset (i32 const/add/mul/sub, local.get/set, block/loop)
into transformer layers, and use `wasmi` as the reference oracle for free:
every instruction step can be replayed through the real interpreter, exactly
as Qwenputer replays RISC-V traces through its reference machine. WASM is
easier to compile than RISC-V: a typed stack machine with structured control
flow and no register allocation.

Entry gate: compiled i32 ALU + locals in 1-2 layers execute straight-line
programs and match `wasmi` on all instructions and random programs.

Use cases this unlocks:

1. **Exact arithmetic** where LLMs guess digits (big multiply, modular
   arithmetic, checksums, bit operations) - Qwenputer: `mul_big` 55% -> 97.5%.
2. **Code execution with no external runtime** - deterministic, offline,
   no host sandbox to escape.
3. **Self-validation before answering** - run the drafted program on the input
   in-weight and only emit a result the execution agrees with (pairs with the
   AST-edit path A).
4. **Interpretable traces** - the stack, locals and instruction stream are the
   reasoning trace, unlike latent reasoning.
   Getting it working means: per-instruction state snapshots (`pc`, stack,
   locals) dumped as JSONL; step-by-step replay through `wasmi` with the first
   divergence flagged; the traces doubling as supervision for the model's
   *interface* to the CPU (when to invoke it, how to read results) without
   training the CPU itself; and trace-based probes for auditing why an answer
   came out.
5. **Exact state machines** - parsers, tokenizers, CRC/LFSR, calendar and
   protocol logic as certified subroutines.
   Extended to the inference loop this enforces workflows: (a) validate a
   step after generation, (b) mask logits during generation so an invalid
   transition is impossible (grammar-constrained decoding with a real PDA),
   (c) drive the whole loop (`plan -> tool_call -> verify -> respond`) with the
   state in linear-attention memory. Needs a hook between generator and
   sampler that reads the compiled state per step.
6. **Memory in attention state** - WASM memory mapped onto linear-attention
   state (Qwenputer's DeltaNet RAM); a testbed for recurrent-state and KV work.
7. **Add exactness to an existing model without retraining** - the CPU layers
   are compiled, not learned, so they can be prepended to any base checkpoint
   (Qwenputer does this to Qwen3.5-4B and leaves its weights untouched): bolt a
   WASM CPU onto an imported Qwen/MiniCPM model.
8. **Visits as clock cycles** (FerrisRes-specific) - each looped `visit` is one
   instruction cycle over the same compiled weights; loop count = program
   length and KV sharing keeps the state cost flat. A looped computer few
   other engines can express.

### Further use cases for the in-weights CPU

- **Bit-exact replay**: every inference step is reproducible from the trace
  (unlike latent reasoning) - regression tests, incident debugging, audits.
- **Stateful rollback**: snapshot/restore the machine state to try a branch and
  undo it exactly (the KV cache cannot do this for speculative decoding).
- **Armor policy enforcement**: a compiled automaton that classifies,
  quarantines or refuses transitions at inference time - the security policy
  lives in the weights, not the prompt. This is the strongest fit with our
  safety work.
- **Certified output**: emit an answer only if an in-weight checker
  (arithmetic identity, schema, type check) still passes.
- **Draft verification** for speculative decoding: validate n-gram drafts
  exactly before acceptance.
- **Exact scratchpad**: intermediate values in memory instead of hidden state -
  chain-of-thought without the tokens.
- **Tool-free utilities**: hashing, base64, date arithmetic, regex, UUIDs.
- **Multi-session filesystem**: a small in-state filesystem surviving across
  conversations (Qwenputer: 7.8 -> 83.3 multi-session recall).
- **In-weight test execution as a training reward**: verifiable reward without
  a teacher.

### Existing features to wire up (`feat/wire-up`)

| feature | state | wiring |
|---|---|---|
| `circular_kv` | fully implemented, zero users | replace the O(window) StreamingLLM compaction copy in the generators |
| WASM sandbox | wired into the cognitive pipeline, `wasm_sandbox_enabled: false` default | CLI flag to enable it |
| SRFT/TurboQuant KV | rotation + Lloyd-Max just added | expose via `--kv-cache`, measure PPL, then decide the default |
| MoE expert upload | `upload.rs` TODO | GPU training from a MoE checkpoint |
| Sparse ternary dispatch | kernel exists, `gpu_forward` doesn't use it | GPU speedup on the ternary path |
| GPU RoPE in `model_mapper` | TODO | GPU inference for that path |
| CPU cached decode for hybrid attention | refuses `Hybrid3To1` | CPU parity |

## Queued: context notes (`feat/context-notes`)

The realtime conversation state designed in `docs/context-management.md`:
a rolling summary, open jobs and pinned facts, with importance-weighted
compaction (`compact_messages`): the system prefix is pinned by role, a later
`System` rule stays pinned even when its score is low, the last
`MIN_KEEP_TURNS` turns are kept, and the rest is summarised. Milestone 1 is a
tested CPU-side `ContextNotes` module (pinned facts with source and evidence,
importance scoring, deterministic compaction under a token budget); milestone
2 wires it into the agentic loop behind a flag.

### More in-weights CPU candidates

Following the AST/tooling work in the agentic loop (`.agentic-loop/`, the
`fix/agentic-tools` line): the in-model counterpart of host-side AST tooling
is a compiled type checker / validator that rejects ill-typed edits before
they are emitted. Full candidate list, all queued:

| candidate | what it does | why it fits |
|---|---|---|
| in-state memory manager | allocate/pin/evict rows of linear-attention state as a heap | expert residency, KV sharing |
| compiled KV/context policy | eviction/compaction as an exact state machine | replaces heuristics in `circular_kv`, works with prefix cache |
| in-weight index / database | insert, lookup, delete rows in state | Engram + RAG store inside the model |
| in-weight filesystem | persistent files across sessions | multi-session memory without external storage |
| in-weight type checker / validator | reject ill-typed AST edits or JSON pre-emission | certified output, pairs with the AST-edit path |
| in-weight tool router | pick the tool by exact conditions, marshal args | complements tool calling |
| in-weight tokenizer / detokenizer | exact BPE encode/decode in the forward pass | tokenizer-free interfaces |
| in-weight crypto / provenance | hashes, signatures, checksums exactly | matches the provenance discipline |
| in-weight scheduler | priority queue for the agentic loop | the workflow state machine, upgraded |
| in-weight game VM | CHIP-8 or similar | cheap capability benchmark for the whole stack |

First three after the WASM CPU spike proves the mechanism: memory manager,
compiled KV policy, in-weight index (they feed long context and memory).

## Queued: supervisor for self-improving mode (`feat/supervisor`)

When the self-improving loop rebuilds the process that is serving, the
listener must survive. `ferrisres supervise` owns the listening socket and
spawns the worker:

- worker inherits the socket (systemd-style `LISTEN_FDS`), so a restart never
  drops the port;
- restart on crash/exit with exponential backoff;
- upgrade protocol: build -> `frs/verify` gate -> drain in-flight -> atomic
  swap -> restart -> health check -> rollback on failure;
- audit trail per upgrade (binary hash, verify status, rollback reason).

The validation step can reuse the tree-sitter WASM grammars from the
agentic-loop AST engine through the `wasmi` sandbox, so edits are parsed by the
same engine before a build.

## Queued: 1M in / 1M out (`feat/million-context`)

Target for the Small profile: accept 1M tokens and stream 1M tokens out.
The engine does not need to hold 1M tokens of dense state at once - it
loops over the input in bounded chunks while far state stays compressed.

- **Chunked prefill**: process the prompt in W-token windows (W = 4k-32k),
  folding each finished window into block summaries / 2-bit SRFT KV, then
  continuing. Working memory is O(W + compressed), loop count 1M/W.
- **Streaming output**: sink + recent-window eviction (wire `circular_kv`)
  keeps the cache bounded while generating; resumable output streams so a
  multi-hour run can checkpoint and continue.
- **Compression defaults**: 2-bit SRFT KV and BlockAttnRes+MLA (both in
  flight) are what make the far context cheap.
- **Positions**: YaRN validated at 1M (currently 32k).
- **Allocation**: paged/growing KV instead of the upfront `max_seq_len`
  allocation in `LayerKVCache`.
- **Honest limit**: a 3B-class model cannot do 1M in 8 GB without very
  aggressive compression; the 111M/Small profile is the target, and
  wall-clock (hours for 1M output) is the remaining cost.

Guest expert models keep their own native window; the outer context is
FerrisRes's.

## Heads inventory (embedded-MoE / looped backbone)

| head | state | purpose |
|---|---|---|
| LM head | shipped | next-token |
| MTP head | shipped (`MtpHead`, `mtp_loss_weight`) | multi-token prediction, feeds speculative decoding |
| EE domain heads (`src/inference/ee.rs`) | shipped helpers | HDL/Verilog validator with logit masking, Gerber/SPICE + DRC, RF/waveform regression, PWM/power; only relevant to an EE-specialised model |
| concept tokens (`<concept>`) | shipped | retrieve/store boundary for concept memory (not a head) |
| decision head | branch `feat/decision-head` (Jev-style calibrated) | abstain/stop/route decisions |
| halting head | `feat/halting-head` (alpha line) | per-token adaptive loop depth, ACT ponder loss |
| shallow-loop draft head | proposed | loop-native speculative decoding (LoopMax/LoopD) |
| tool-intent head | proposed | classify a tool call before generating it |
| copy/pointer head | toy in Co-LMLM | exact copying from retrieved content |
| continuous-query head | toy in Co-LMLM | retrieval queries mid-forward |
| reward/verifier head | proposed | self-improvement and best-of-n |

Full inventory of existing `*Head` structs in the tree (2026-12-19):

| head | file | role |
|---|---|---|
| LMHead | `src/model/lm_head.rs` | next-token |
| MtpHead | `src/model/cpu_block_attn_res.rs` | multi-token prediction |
| VisionHead, SpeechHead, VideoHead | `src/model/generation_head.rs` | multimodal generation |
| AstHead | `src/inference/formal.rs` | emits typed AST nodes instead of flat tokens - **in scope** for the AST-edit / in-model type-checker work |
| DiagnosticHead | `src/inference/medtech.rs` | patient deterioration |
| PostgresMutationHead | `src/inference/erp.rs` | PostgreSQL mutations |
| MockInterventionHead | `src/inference/igaming.rs` | iGaming intervention (mock) |
| PLCActionHead | `src/inference/scada.rs` | PLC control signals |
| RemediationHead | `src/inference/aiops.rs` | K8s remediation actions |
| ProteinFoldingHead, FirewallActionHead, VectorMapHead | `src/inference/science2.rs` | science/security regression heads |
| ActionHead | `src/inference/vla.rs` | VLA action output |
| DriveByWireHead | `src/inference/lidar.rs` | vehicle control |
| RoutingHead | `src/inference/supply_chain.rs` | route generation |
| TactileHead | `src/inference/tactile.rs` | per-actuator projection |
| OrderHead | `src/inference/trading.rs` | trading orders |
| WaveformHead, PwmHead | `src/inference/ee.rs` | RF waveform regression, PWM/power |
| CircularWriteHead | `src/inference/circular_kv.rs` | ring-buffer write pointer (not a model head) |

`AstHead` is in scope for the remaining work: it is the structured-output
head that pairs with the AST-edit action space and the in-model type checker.

### Additional in-weights CPU candidates (second list)

| candidate | what it does | why it fits |
|---|---|---|
| in-weight hash table | dedupe / repetition detection within one generation (a compiled Bloom filter suffices) | the model's weakest exact operation |
| in-weight stack / queue / heap | structured scratchpad storage | the agentic loop needs more than flat memory |
| in-weight sorting | deterministic ordering for plans and candidate ranking | exact, small |
| in-weight diff/patch applier | apply a unified diff exactly | pairs with AST edits |
| in-weight parser for the tool-call DSL | validate its own `<tool_call>` grammar before emitting | pairs with the tool-intent head |
| in-weight serializer | read/write agent state (checkpoint the loop to the external FS) | supervisor restart/handoff |
| in-weight capability check | is this tool allowed / does this model support this op | ties into Armor policy |
| in-weight clock / budget tracker | step counts, token budgets, deadlines | agentic loop control |
| in-weight codec | the same 2-bit SRFT dequantiser inside the model | read its own compressed memory consistently |
| in-weight n-gram counter | maintain the speculative pool exactly inside the loop | replaces the host-side pool |
| in-weight constraint solver | tiny SAT / linear solve for planning feasibility | exact reasoning aid |
| in-weight unit converter / rational arithmetic | exact answers in word problems | exact, small |
