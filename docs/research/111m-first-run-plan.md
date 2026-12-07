# First 111M (`frs-s`) training run — parameter allocation and config

Status: **decision, 2026-12-07.** Read-only analysis of the current worktree; no
code was changed. Facts marked **[M]** are measured from code/artefacts, **[E]**
are estimates.

## 1. Parameter budget

Assumptions (the shape pinned by `docs/model-card-frs-s.md` and asserted by
`documented_small_parameter_count_is_111m`, `src/training/f32_trainer.rs:3954`):
hidden 768; 16 query heads, 1 KV head, head_dim 48 (q_dim 768, kv_dim 48); FFN
2048 per expert, 2 experts, top-1; 8 stored layers; vocab 32,768 **including**
the 33 specials (`docs/tokenizer.md`); final norms 2h. Counts use the trainer's
own formula (`F32Config::param_count`, `f32_trainer.rs:131`). MTP = `2h + 2h²`
(`f32_trainer.rs:380`) and reuses the main vocab projection, so it is **not** a
second 32k head.

| head mode | embedding + head | body (8L) | MTP | total incl. MTP | fits ~111M as |
|---|---:|---:|---:|---:|---|
| **tied** | 25.17M | 85.56M | 1.18M | **111.91M** | 8L / FFN 2048 (base 110.73M) |
| rank-256 factored | 33.75M | 85.56M | 1.18M | 120.50M | 8L / FFN 1824 = 112.24M, or 7L / FFN 2048 = 109.80M |
| untied | 50.33M | 85.56M | 1.18M | 137.08M | 6L / FFN 1920 = 112.15M, or 5L / FFN 2048 = 104.99M |

Per stored layer: 10.695M (attention 1.33M + 2×4.72M experts + router/norms).
The tied 8L total is exactly **110,729,480** [M]. Untied is 135,895,304 (+22.4%)
[M]. Rank-256 = `768×256 + 256×32768 = 8.59M`, saving 16.58M versus untied but
still +8.59M versus tying.

**Implementation constraint [M]:** `F32Config` has only a `tie_embeddings: bool`
(`f32_trainer.rs:104`) and `param_count` has only tied/untied branches; there is
no `--factorised-head` flag in `src/main.rs`. A rank-256 head is a code change,
not a config choice, so it cannot be the first run.

## 2. Recommendation

**Tie embeddings and head; 8 stored layers, FFN 2048, 2 experts, visits 2.**
Allocate the 1.18M MTP head in the budget and enable it from step 0 (see §3):
MTP and RiRoPE are supported on GPU now.

Why: tied is the only implemented layout that lands on 111M, it matches the
model card, and it is the shape the parameter test pins. Untied wastes 25.17M
(≈2.4 layers). Rank-256 needs new tensor code and, even then, buys nothing
measurable at this scale while costing a layer or ~11% FFN width.

Cost in expressivity: the output projection is the embedding matrix (no
independent head scale/bias), the table is shared between input and output
gradients, and NF4 quantisation applies to both roles. These are acceptable for
a 111M model whose head already dominates; revisit factorisation only after
run 2 shows a head-bound loss.

**MTP/RiRoPE decision:** both are **supported on `--device gpu` now**. PRs
#103 (MTP) and #104 (RiRoPE) are merged on main at `fc1357f`, and a T4 smoke ran
`--device gpu --precision f32 --mtp-loss-weight 0.5 --rirope-block-size 8`
successfully: parity 5/5 including the MTP and RiRoPE cases, loss 10.53 → 8.21,
and a checkpoint was written. They are now **resumable**: FRTRAIN1 version 6
stores the MTP weight and RiRoPE spec, and `--resume` restores both on CPU and
GPU. They still must be present from the first step of the lineage, and a flag
repeated on resume must match the stored value. MTP requires `--precision f32`.
The shipping Small should include them
from step 0 if wanted; budget **+1,181,184 params** for the MTP head
(111,910,664 total tied+MTP). Keep **RiRoPE block 8** as the default reference.
The gate run in §3 enables both; it is still a gate, not the shipping
checkpoint.

## 3. Exact first-run config

All flags below exist in `src/main.rs` (`Train` subcommand). No invented flags.

```bash
ferrisres train \
  --data runs/frs-s-agentic-32k/train.jsonl --data-format jsonl \
  --tokenizer artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json \
  --chat-template agentic --vocab 32768 \
  --hidden-dim 768 --num-blocks 8 --block-size 1 \
  --heads 16 --kv-heads 1 --head-dim 48 --intermediate 2048 \
  --visits 2 --experts 2 --tie-embeddings \
  --precision f32 --mtp-loss-weight 0.5 --rirope-block-size 8 \
  --seq-len 4096 --batch-size 32 \
  --learning-rate 0.0003 --tokens 200000000 --seed 42 \
  --device gpu --checkpoint-every 200 --log-every 10 \
  --val-data runs/frs-s-agentic-32k/val-packed/shards/val-00000.bin \
  --val-every 250 --val-windows 32 \
  --target-params 111000000 \
  --output runs/20261207-frs-s-agentic-gate/ckpt
```

Every omitted flag is deliberate: `--experts` 2, `--visits` 2 (fixed `visits`
is all the trainer supports, `train_loop.rs:571`). MTP and RiRoPE are **not**
omitted: both are supported on the GPU path and this is the first step of the
lineage, so the flags above are the intended gate configuration. A later
`--resume` may omit them (they are read from the version 6 checkpoint) or repeat
the same values; differing values are refused by name.

- **Tokenizer:** `frs-tokenizer-32k`, version **0.2.0**. The committed
  `artifacts/frs-tokenizer-32k/0.1.0/tokenizer.json` has only **18** added
  specials; it lacks `<plan>`, `<step>`, `<reasoning>`, `<done>`, `<delegate>`,
  `<pause>`, `<quarantine>`, `<withhold>`, `<concept>` and their closers [M].
  Retrain it with the full 33-token block from `docs/tokenizer.md` before this
  run; `--vocab 32768` and the model head then match.
- **Chat template:** `ChatTemplate::Agentic` (`dataset.rs:219`, renderer at
  `1094`). It emits `<plan>` for system, `<user>`, `<reasoning>`, `<step>`,
  `<tool_result>`, and always appends `<done>`.
- **Data format:** JSONL here so `--chat-template` and `--tokenizer` are applied
  by the trainer (`main.rs:1171–1198`). For the full 200M-token production run,
  pre-render and pack to u16 first; then use `--data-format tokens --vocab
  32768` and drop `--tokenizer` (refused with tokens, `main.rs:1129`). The shape
  is identical.
- **Validation:** `--val-data` must be a packed u16 shard and must not be the
  training shard (`main.rs:1210`). `val.jsonl` is **not** accepted; pack the val
  split first with the recipe below.

### 3.1 Corpus size, the 200M schedule, and the val shard

**Corpus reality [M]:** `scripts/agentic_corpus/generate.py` writes
`runs/frs-s-agentic-32k/` (about **6.7 MB**, 543 records from this checkout,
roughly **1.7M unique tokens** with 0.2.0). A `--tokens 200000000` schedule
therefore passes over it about **120×** (`200M / 1.7M ≈ 118`). That is a
**gate** run — it proves the stack, parity, loss trend and checkpointing — not a
shipping pretrain. For real training, either expand the corpus (more licensed
sources, not repetition) or train on the packed **208M-token shard** with
`--data-format tokens --vocab 32768` and no `--tokenizer` (`main.rs:1138-1173`).
The conservative Kaggle gate kernel in `scripts/kaggle/frs_s_gate/` runs
2M tokens at seq 512 / batch 4 (about one epoch) for the same reason.

**Pack the val split with 0.2.0.** `ferrisres corpus build` selects the tokenizer
from a JSON plan and writes `shards/*.bin` — the same u16 LE format `--val-data`
reads. The builder splits documents by SHA-256, so set `val` just below 1.0
(`1.0` is rejected because it leaves no training documents) and `seq_len` 1 so
no short record is dropped as a partial window:

```bash
cat > runs/frs-s-agentic-32k/val-plan.json <<'JSON'
{
  "name": "frs-s-agentic-val",
  "version": "0.2.0",
  "seq_len": 1,
  "seed": 20261207,
  "tokenizer": {
    "kind": "bpe",
    "path": "artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json"
  },
  "sources": [{
    "id": "frs-s-agentic-val",
    "kind": "local",
    "path": "runs/frs-s-agentic-32k/val.jsonl",
    "licence": "AGPL-3.0-or-later",
    "revision": "0.2.0",
    "weight": 1.0
  }],
  "split": {"val": 0.999999, "heldout": 0.0}
}
JSON
target/release/ferrisres corpus build \
  --plan runs/frs-s-agentic-32k/val-plan.json \
  --out runs/frs-s-agentic-32k/val-packed
# -> runs/frs-s-agentic-32k/val-packed/shards/val-00000.bin
```

Caveats, verified from `src/corpus/{plan,build}.rs`: the builder reads the
`text` field from JSONL, so the one messages-only val record is dropped
(`jsonl_missing_text`) — render mixed-shape records to text first if every val
record must be scored; and `val: 0.999999` drops a negligible hash fraction. The
trainer reads its own `--seq-len` windows from the packed stream, so a plan
`seq_len` of 1 keeps all tokens without forcing 1-token training windows.

## 4. Agentic data plan

The corpus must exercise the loop, not just chat:

1. **plan/step/done** — every example carries a system `<plan>` and ends in
   `<done>`; multi-step examples have several `<step>` blocks. Cap
   `<reasoning>` to a short field: the Mirage lesson is that a 111M model
   should not spend capacity on long CoT.
2. **Tool calls/results** — JSON call arrays and `<tool_result>` payloads,
   including error/retry turns. **Mismatch to fix [M]:** `render_agentic` uses
   `<|tool_call_start|>` / `<|tool_call_end|>` (`dataset.rs:994`), not the
   `<tool_call>` specials in the vocab, and the current stop set is `<done>`,
   `</tool_call>`. Either change the renderer to the special tokens or add
   `<|tool_call_end|>` to the stop set; otherwise a tool turn will not stop.
3. **`<quarantine>`** — every OCR/tool output from untrusted media is wrapped in
   `<quarantine>…</quarantine>`; include prompt-injection attempts inside it and
   responses that quote but do not obey, using `<withhold>` where appropriate.
4. **Vision delegation** — `vision_describe` calls exactly as in
   `scripts/vision/agentic-vision-sample.jsonl`: the model calls the tool and
   answers from object ids, rather than baking a VLM in.

**Minimal validation set:** 500 held-out examples, 40% text chat, 20%
tool-call/result, 15% quarantine/injection, 15% vision delegation, 10% German.
Score val NLL plus structural rates: `<done>` termination, valid tool JSON,
`<quarantine>` coverage of OCR spans.

## 5. Gates and risks

- **Loss must fall** (`initial_loss > final_loss`); a flat 500 steps or NaN is
  an abort (`docs/training-runbook.md`).
- **MTP accounting:** the `--target-params` check compares the pre-MTP base
  (110,729,480; `main.rs:1317`). On the GPU path the summary's `parameter_count`
  is also the base shape (`gpu_train_loop.rs:385`), so it does **not** grow by
  1,181,184 when MTP is on; a missing growth is not an MTP failure. MTP is
  proven by the parity case and by the trainer building the subgraph whenever
  `--mtp-loss-weight != 0`. The allocated total with the head is **111,910,664**
  (+1,181,184).
- **Bit-identity when off:** with neither flag the path is the pre-change path;
  a smoke run with the same seed must reproduce the same loss. Any drift is a
  bug.
- **Measure:** tokens/s (report `token_passes`, wall clock), train loss curve
  (`<output>.loss_curve.csv`), val loss every 250 steps, parameter count, RSS.
- **Abort:** NaN/inf; val loss rising for two consecutive passes; val–train gap
  widening; throughput < ~50% of the smoke run; quota exhausted.

## 6. Open questions (measure, do not assume)

- **Fixed vs sampled visits.** The card wants `R∈{2..10}`; the trainer supports
  one fixed `--visits` only. Run 1 uses 2; is 2 enough, or does quality need 4?
- **MTP weight.** 0.5 is a test sanity value, not a recommendation. Sweep
  {0.1, 0.2, 0.5} on the fresh MTP run.
- **LR.** 3e-4 constant is an estimate; there is no warmup/schedule in
  `train_loop.rs`.
- **Seq length.** 4096 is a gate compromise; the card targets 8192.
- **Factorised head.** Would rank-256 at 8L/FFN 1824 beat tied at 8L/2048? Needs
  code, then an ablation.
- **Tokenizer specials.** Whether 32k with 33 specials still meets fertility
  targets is unmeasured until 0.2.0 is built.

## 7. Tool-call marker alignment (risk #2 resolved)

The agentic path previously mixed vocabularies: `render_agentic`
(`src/training/dataset.rs`) emitted LFM `<|tool_call_start|>...<|tool_call_end|>`
markers that are **not** in `SPECIAL_TOKENS`, while the stop set and
`src/inference/tool_search.rs` used `</tool_call>`. Tool turns could therefore
fail to tokenise as specials and fail to stop. This is now aligned on the frozen
specials: agentic tool definitions use `<tool>...</tool>`, calls use
`<tool_call>{"name":...,"arguments":...}</tool_call>`, and results use
`<tool_result>...</tool_result>`. LFM prompts/rendering remain unchanged for the
`Lfm` template only; `parse_tool_call` keeps the LFM form as a tolerated
fallback for old output.

The 0.2.0 tokenizer rebuild recipe is
`scripts/tokenizer/rebuild_agentic_32k.sh` (`--corpus DIR --out DIR`); it trains
`--vocab 32768` and verifies all 33 specials in `special_tokens.json` before
printing PASS.
