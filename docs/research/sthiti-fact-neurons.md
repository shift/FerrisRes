# Sthiti: two neurons per fact, and what FerrisRes could do with them

Status: **assessment, 2026-12-05.** Read-only: nothing was built, loaded or run.
Sources: sthiti branch `main` at `dba4e9a`, read on 2026-12-05 (`README.md`,
`sthiti/memory.py`, `sthiti/core.py`); FerrisRes at `b14d74e`. Line numbers are
FerrisRes's.

A first pass was delegated to a subagent. Checking its citations against the
code changed the verdict, so §5 records what changed.

## 1. What sthiti does

sthiti teaches a dense model one new fact at a time after release, without
changing a weight the model already had. Each subject gets **two neurons in one
early feed-forward layer**. They recognise the subject's name, stay silent on
every other input, and add the answer where the name appears.

Three parts are closed form. One is fitted.

| part | rule | source |
|---|---|---|
| key | `key = (S + lam I)^-1 (k - mu)`, where `k` is the layer's input at the last token of the subject's name, and `mu` and `S` are the mean and spread of that input over ordinary text | README "How it works"; `memory.py` `Calibration.solve` |
| threshold | halfway between the subject's own lowest score and the highest score of anything else: the 99.99th percentile of ordinary text, and every other stored name | `memory.py` `gate_rows`, `QUANTILE = 0.9999` |
| value | one vector `V`, fitted with 20 to 40 Adam steps so that the frozen model answers. Only `V` is trained | README; `core.py` `STEPS = 40` |

The layer computes `down(silu(gate . x) * (up . x))` and has no bias. With
`D = 6` the pair is:

```
z   = beta * (w . (x - mu) - tau)
u   = c . x                      about 1 on every token; stands in for the missing bias
out = (silu(z) * u - silu(z - D * u) * u) * V / D
```

The output is about `V` well above the threshold and about nothing below it.
Written as weights, the pair is gate rows `g` and `g - D*c`, up rows `c` and
`c`, and down columns `V/D` and `-V/D`, with
`g = beta * (w - (tau + w . mu) * c)` and `beta = 24 / (lo - hi)`.

sthiti accepts only a model whose activation is SiLU and whose layers are all
dense gated feed-forward layers. It refuses everything else: mixtures of
experts, LFM2, and GeLU models (`core.py` `_check`).

## 2. What it has shown, and its own limits

Every number is the author's, measured on Qwen3.5. None was reproduced here.

- **Retention.** 1,000 facts learned one at a time on Qwen3.5-0.8B: 52.4% of
  the earlier facts answered in a new wording, and 98.1% / 99.1% of known facts
  kept. LoRA on the same stream, given more wordings per fact, kept 5.7% of the
  earlier facts and 29.7% / 24.1% of the known ones.
- **Less learning per fact.** In one round on the 4B, sthiti answered 69.8% in
  a new wording against 88.7% for LoRA. Its advantage is what it does not
  break.
- **A fact reaches every question about its subject.** After a made-up fact
  about a subject the model knew, it kept its other known answer 25% of the
  time. With `preserve=True` it kept 80.5%, at the cost of new wordings on
  facts it had wrong.
- **Collisions.** 20 of 1,000 subjects were switched off because they could not
  be told apart from an earlier name (41 when each fact came with extra
  wordings).
- **Scope.** Only single-subject facts with short answers are tested. Documents,
  procedures and two-hop questions are not.
- **Size.** Each subject adds `6 x hidden` parameters. A transformers
  checkpoint keeps one feed-forward width, so every layer is padded with zeros:
  0.29 MB per subject on the 0.8B, and 56% more feed-forward work at 1,000
  subjects.

## 3. Can FerrisRes use it?

| route | answer | why | evidence |
|---|---|---|---|
| as a dependency | **no** | sthiti imports `torch`, `transformers` and `datasets`. The Rust crate has no Python binding | sthiti `core.py`; `Cargo.toml` |
| load a sthiti checkpoint | **no** | sthiti widens `intermediate_size` and zero-pads `gate/up/down_proj` in every layer. The HF loader is Gemma-shaped: it requires `text_config` and slices feed-forward tensors with the config's width | `memory.py` `grow`; `core.py` `_slot`; `gemma_mapper.rs:595`, `:1949` |
| the technique on the f32 HF path | **no** | its dense layers use GeLU, not SwiGLU (§3.1) | `gemma_mapper.rs:2839` |
| the technique folded into student weights | **no** | every student linear is ternary with one scale per matrix, and the pair's threshold lives in exact magnitudes | `cpu_linear.rs:58`, `ternary.rs:31` |
| the technique as an f32 side table on the student | **possible, unproven** | the exported student is SwiGLU, and an addition outside the ternary matrices keeps its magnitudes (§3.2) | `training/export.rs:566` |

### 3.1 The f32 HF path has no SiLU dense layer

`Gemma4Teacher::forward_impl` sends every dense layer to `dense_ffn_gelu`
(`gemma_mapper.rs:2839`, body at `:3416`), whose own comment reads "NOT
SwiGLU". The SwiGLU function `dense_ffn` (`:3390`) has one caller, `moe_ffn`
(`:3491`), and that is the expert path sthiti refuses.

The presets for Llama 3.1, Mistral and Qwen 2.5 (`:944`, `:996`, `:1074`) are
dense (`num_experts: 1`, `:1118`), so they take the GeLU arm as well. I found no
Qwen 3 preset. No checkpoint that FerrisRes runs in f32 is a host for sthiti's
SiLU pair.

### 3.2 The student has the right activation and the wrong precision

The exported student sets `use_gelu: false` (`training/export.rs:566`), so
`cpu_ffn` computes SwiGLU (`cpu_block_attn_res.rs:766`). But `ffn_gate`,
`ffn_up` and `ffn_down` are `CpuLinear` (`:115`-`:117`), and
`CpuLinear::from_weight` quantises each matrix to `{-1, 0, +1}` with one absmean
scale (`cpu_linear.rs:49`-`:58`). Folding `g`, `c` and `V/6` into those matrices
destroys the relation between them.

A side table does not touch them. It stores `key`, `beta`, `tau` and `value`
in f32, evaluates the gate on the layer's input, and adds the result to the
feed-forward output. The insertion point is after `cpu_ffn` and before
`post_ffn_norm`: `forward_ffn_parallel` (`cpu_block_attn_res.rs:312`-`:315`),
`forward_ffn_with_routing` (`:383`-`:387`) and the decode path
(`cpu_generator.rs:801`).

Three consequences follow.

- **Nothing can be imported.** The key is read from the student's own hidden
  states, and the output passes through `post_ffn_norm` before the residual. A
  fact authored on another model does not transfer. sthiti says the same: moving
  facts to another model is replaying them.
- **The value must be fitted on the student.** The key and the threshold are
  linear algebra: a covariance, a Cholesky solve and a quantile. The value needs
  a gradient at one layer of the student. Whether `src/training/backward.rs`
  provides one is the first thing a prototype checks. The f32 student used in
  distillation (`Gemma4Student`) has a SwiGLU helper (`swiglu_ffn`,
  `gemma_mapper.rs:4514`), so it is a second place to collect inputs and
  gradients. What is learned there still has to be served by the ternary
  student.
- **A learning loop would have to be written in Rust.** sthiti can serve only
  as a reference for the rule, never as the authoring tool for a FerrisRes
  model.

### 3.3 Cost

By arithmetic from `model-tiers.md`, not measured: `6 x hidden` parameters per
subject is 12 KB in f32 for Nano (hidden 512), 18 KB for Small (768) and 24 KB
for Base and Large (1024). As a side table, each subject costs about
`3 x hidden` multiply-adds per token. At 1,000 subjects that is about 2.3 M per
token for Small, near 1% of a Small forward. There is no padding, because the
table does not change any layer's width.

### 3.4 What FerrisRes already has

By their module headers, `concept_memory.rs` retrieves stored programs by
embedding similarity, `episodic_memory.rs` stores experiences, and
`consolidation.rs` replays them. On those headers, none of the three adds to a
forward pass. LoRA (`training/lora.rs`) trains with gradients and has the
forgetting that sthiti is built to avoid. The technique
would therefore be new to FerrisRes: a per-subject, gate-controlled addition
that leaves the released checkpoint unchanged.

## 4. What `self-editing.md` already decides

`self-editing.md` is the standing position on edits to a released model. The
model may propose a change. It may never decide that the change is acceptable.
Three of its rules apply to fact neurons.

- **Acceptance.** Without an answer key, sthiti has the model write its own
  study questions and check them itself. That is an edit accepted on the model's
  own claim, which `self-editing.md` excludes. Only the form with a question and
  an answer could be proposed, and acceptance would stay with the evidence record
  and the human approval.
- **The evaluated artefact is the served artefact.** `self-editing.md` requires
  evaluating the merged, re-quantised model, not an adapter beside f32 masters.
  A ternary merge cannot carry the pair (§3.2), so a side table is the only
  possible form. The table would then have to be part of the versioned artefact
  and named in its manifest. It could not be a file that changes after
  evaluation. The student already keeps small tensors in f32 beside the ternary
  weights (`cpu_block_attn_res.rs:4092`), so the form itself is not new.
- **Scale.** At 111 M, `self-editing.md` calls a handful of facts plausible and
  thousands not viable, because edits do not scale to that count. sthiti is built
  so that one more fact costs the same as the first, and its reported runs are
  1,000 facts. Those runs are on models of 0.8B parameters and above, so they do
  not settle the question for a Small student.

## 5. Corrections to the delegated first pass

| the first pass said | the check found |
|---|---|
| the f32 HF path has the same SwiGLU math and is the host | its dense layers use GeLU (`gemma_mapper.rs:2839`). There is no f32 host |
| the hook is `gemma_mapper.rs:3491` | that is the per-expert call inside `moe_ffn`, a path sthiti refuses |
| about 9.2k parameters per subject at hidden size 1536 | 1536 was assumed. The rule is `6 x hidden`; §3.3 uses the tier widths |
| FerrisRes already supports Llama 3.x, Mistral and Qwen 2.5 as hosts | the presets exist, but they are dense and take the GeLU arm (§3.1) |

Unchanged after checking: sthiti's rule and weight layout; the ternary and
loader findings; the licence and the absence of a Python binding; the absence
of an equivalent mechanism.

## 6. Open decisions

These belong in `adr-index.md` if a prototype is ever proposed. This note does
not decide them.

- **FR-030** trains durable theory and *retrieves* changing facts. Fact neurons
  would be a third route, for one kind of fact. Which facts belong there rather
  than in retrieval?
- **FR-032** adapts to a principal and never lets inference grant authority. A
  fact neuron fires on content and checks nothing. One table per process would
  answer every principal with every principal's facts, so the table has to be
  chosen per principal before the forward pass.
- **FR-022** makes releases immutable. A side table keeps the released
  checkpoint byte-identical. That is the reason to prefer it over folded
  weights.
- **FR-007** and the NOTICE rule. sthiti is Apache-2.0, which is compatible with
  an AGPL-3.0-or-later engine in that direction. A port carries the attribution,
  the change notice and the patent grant.

## 7. What a prototype would have to show

FR-020 applies: the counts are stated before the run, and failures are kept.

1. **The gate behaves on the student.** For a stated set of subjects, the pair
   is within a stated bound of `V` at the subject's own wordings, and below a
   stated bound on a fixed set of other inputs. This is a unit test on recorded
   layer inputs and needs no training.
2. **A value can be fitted on the student.** The smallest model sthiti reports
   on is 0.8B parameters. Nano is 46M.
3. **The answer appears.** A count of learned facts answered in a held-out
   wording, next to a count of known facts kept, before and after.
4. **The cost is measured.** Decode rate with the table at 0, 100 and 1,000
   subjects.

The first step is small: one module for the pair and one test. The delegated
pass estimated a full learning loop in Rust at 70 to 100 hours. That estimate
was not checked, and it predates §3.1.

## 8. Verified here, and not verified

**Verified by reading.** sthiti's rule, weight layout, refusals, calibration
cache and reported numbers at `dba4e9a`. In FerrisRes at `b14d74e`: the
activation of each feed-forward path, the single scale of the student's ternary
linears, the Gemma shape of the HF loader, the presets that exist, the SwiGLU
setting of the export, and the licence.

**Not verified.**

- Nothing was compiled or run.
- No sthiti checkpoint was loaded into FerrisRes. The refusal of that route
  follows from the loader's code.
- That the Llama, Mistral and Qwen 2.5 presets take the GeLU arm follows from
  `num_experts: 1`. No checkpoint was loaded.
- No cost was measured. §3.3 is arithmetic.
- No gradient seam on the student was found or ruled out.
- The GPU inference paths were not examined.
- The rest of `src/inference/` was not audited for an existing equivalent.
- sthiti's numbers are the author's.

## 9. Recommendation

Do not adopt sthiti, and do not port it now. The f32 path cannot host it, and
the student needs a learning loop that does not exist. This agrees with
`self-editing.md`: retrieval for facts at scale, and a gated edit for a handful.

Keep this note for one question: *can a Small student learn a single fact into
an f32 side table without losing a known one?* That question is worth one
prototype after the first student is trained and evaluated, and not before.
