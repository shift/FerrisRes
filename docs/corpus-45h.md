# Corpus for the 45-hour run

Status: **budget and plan, 2026-12-11.** No new data has been fetched.

## What the 45 h run can consume

Planning rate: **~250 tok/s** after checkpoint, validation and upload overhead
(the compute rate is 324 tok/s; the host-sync attempt that targeted the gap was
measured and rejected).

| wall clock | tokens |
|---:|---:|
| 11 h session | ~10M |
| 45 h (4 sessions) | **~40M** |
| 45 h, if the two-rank pre-flight scales 1.8–2× | ~70–80M |

## What exists

- `sectionme/ferrisres-pile-60k`: `corpus.txt`, 327,696,043 bytes.
- At the measured 0.25 tok/byte for a Pile mix, that is **~82M tokens** before
  the agentic slice.
- `scripts/agentic_corpus/generate.py` adds the agentic text; the kernel mixes
  it at `AGENTIC_FRACTION=0.04`.
- The mixed shard is built with `frs-tokenizer-32k` 0.2.0
  (sha `1e92eeeb…3e4424`); any other tokenizer is refused.

Consequence: a **single-epoch ~40M-token run fits the corpus**. An 80M-token run
would pass over the stream roughly twice, which is acceptable but must be stated
as repeated data, not as fresh tokens.

## The val split

`mix_and_pack.py` carves `VAL_TOKENS` (default 2M) from the **end** of the
general stream and places the agentic val first, so the fixed first-N val
windows contain both sources. It is deterministic and disjoint from train. The
kernel refuses byte-identical train/val shards. `eval-native` scores the first
`--windows` windows from the shard start, so the same windows are evaluated
every time.

## Todo before a 100M+ token campaign

1. **More licensed data.** 82M tokens cannot supply a 100M+ single-epoch run.
   Add sources to the plan with a licence and revision, not by repeating the
   same file under a new name.
2. **Pre-pack once.** The 45h kernel re-tokenizes 327 MB at the start of every
   session (~20–40 min each, ~1.5–2.5 h of the 45 h). Build `frs-s-mixed` once
   in a CPU session, upload it as a private dataset, and let the kernel reuse
   `shards/train-00000.bin` and `shards/val-00000.bin` when present. Not done
   yet because it is an invasive change to a kernel that must work tomorrow.
3. **British English.** Do not mechanically rewrite American spellings. Weight
   British-English sources in the plan and record that weight in the manifest,
   so the tokenizer and the model see British forms. The persona prompt alone
   does not train adherence.
4. **Held-out honesty.** Keep a held-out split that was never trained on; the
   current val is carved from the training stream's tail, which is fine for a
   training curve but is not a clean benchmark.

## Orchestrator mix (2026-12-11)

The model is the agentic-loop orchestrator, so the procedure share rises from
4% to **10%** (`AGENTIC_FRACTION=0.10`) and the template corpus is generated at
16 MB instead of 8 MB. The sampler shuffles windows, so the agentic block
appended after the general stream is still sampled proportionally; a ~21M-token
run sees roughly one pass over the unique procedure data.

Added this pass:

- `sectionme/ferrisres-agentic-loop-workflow-pairs`: 64 shipped `.workflow`
  files rendered as `task -> workflow_name` and `task -> full workflow` in the
  agentic span order (128 rows, 114,688 tokens after the 0.2.0 tokenizer).
  Source `agentic-loop` `int/latest-2026-11-26`, AGPL-3.0-or-later.
- `scripts/agentic_corpus/render_workflow_pairs.py`: reproduces the Rust
  `derive_task` and `ChatTemplate::Agentic` span order.

Still missing, and it is the quality ceiling:

- **Teacher-generated, harness-verified traces** (`scripts/distill` in
  `agentic-loop`). The pipeline needs `AGENTIC_LOOP_TEACHER_KEY` and a
  `TEACHER_BASE_URL`; neither is available here. Without them the procedure
  data is synthetic templates plus 64 verified workflows, not thousands of
  verified traces.
- **The agentic-template renderer for `messages`/`tools`.** `corpus build`
  accepts only `{"text": ...}`; the workflow pairs are already rendered, but
  teacher traces are not. Emitting them as chat rows and rendering through the
  trainer's own `ChatTemplate::Agentic` is the next integration step.
- A **held-out orchestrator eval**. Use `agentic-loop/evals/` seeds and the
  scenario runner (parse rate, tool choice, refusal, tokens/task), not CE.

At 10% of a 21M-token run, the model sees ~2M procedure tokens. That shapes the
format and the routing habit; it does not make the 111M a workflow generator.
The 4B–8B harness model in `agentic-loop/docs/harness-model.md` remains the
generator; this model routes to it.
