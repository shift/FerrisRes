# 111M real run — data strategy, mixed-shard recipe, and what 5.5 h can buy

Status: **decision, 2026-12-07.** Planning + scripts only; no training was run
while writing this. Facts marked **[M]** are measured from this worktree or the
gate log; **[E]** are estimates. Branch `plan/111m-real-run` is based on
`integrate/agentic-vision-perf` @ `7b27fca`.

## 0. TL;DR

* **Recommendation: (a) one fresh run on a mixed packed shard** — 208M-token
  general text plus a small, repeated agentic control-token slice — with
  `--mtp-loss-weight 0.5 --rirope-block-size 8` from step 0.
* The 5.5 h left this week is **≈ 8.1M tokens after overhead** at the measured
  460 tok/s (9.1M gross). That is **a first real checkpoint and a proven mixed
  pipeline, not a shipping model** (0.08 tokens/param).
* **Resumability [M]:** FRTRAIN1 version 6 now persists MTP presence/weight and
  the RiRoPE spec. A checkpoint created with both resumes on CPU and GPU; the
  loader rebuilds `mtp` before reading `mtp.norm`/`mtp.proj` and restores
  `rope_reindex`. Omit the flags on resume (stored values are used) or repeat
  them exactly; a mismatch is refused by name. This removes the earlier
  one-session limit and makes the 208M shard completable across quota blocks.
* `ferrisres corpus build` **can** list multiple sources, but it cannot ingest
  the pre-packed 208M `train-*.bin`; per-source `weight` is stored and never
  used; packing is `no_cross_document`; and a JSONL file with any line missing
  `text` is dropped **as a whole**, not line by line (`src/corpus/build.rs:706`).
  The mixed shard therefore has to be assembled at the u16 level by
  `scripts/agentic_corpus/mix_and_pack.py`.

## 1. Evidence recap

| fact | value | source |
|---|---|---|
| gate model | 8 stored layers, FFN 2048, 2 experts top-1, visits 2, tied | `docs/research/111m-first-run-plan.md` |
| gate schedule | 977 steps × seq 512 × batch 4 = **2.0M tokens** | gate kernel / log |
| gate loss | **7.87 → 3.50** | gate log |
| gate throughput | **≈ 460 tok/s** | gate log |
| gate parity | **5/5** incl. MTP and RiRoPE | gate log |
| agentic corpus | ~6.7 MB, ~**1.7M unique tokens** | `docs/tokenizer-0.2.0.md` |
| general shard | **208M tokens**, Kaggle `sectionme/ferrisres-corpus-208m-32k` | kernel `dataset_sources` |
| tokenizer | `frs-tokenizer-32k` **0.2.0**, sha `1e92eeeb…3e4424`, 33 specials | `docs/tokenizer-0.2.0.md` |

The agentic corpus is a control-token and behaviour sample, not a language
corpus. Repeating it 120× (the old 200M schedule) teaches the loop but destroys
general language. The 208M shard supplies language; the agentic slice supplies
`<plan>`, `<step>`, `<done>`, `<tool_call>`, `<quarantine>`, `<withhold>` and the
`agentic` chat rendering from step 0, which is mandatory because MTP/RiRoPE
cannot be added to a checkpoint that never had them.

### 1.1 Resume semantics after the version 6 format

The old blocker is fixed in `fix/mtp-rirope-resume`:

* MTP: the version 6 header stores presence and `loss_weight`; the loader
  rebuilds `mtp` before reading `mtp.norm`/`mtp.proj`, so the tensor count and
  Adam state line up.
* RiRoPE: `rope_reindex` (kind, block size, anchor stride) is stored and
  restored. A plain resume continues the same block-local phase geometry.
* Flags: omitting `--mtp-loss-weight`/`--rirope-block-size` resumes with the
  stored values. Repeating a flag is allowed only when it matches the
  checkpoint exactly; a different value is refused by name. Enabling either
  feature on a checkpoint that does not have it is still refused.

A checkpoint written before version 6 has no feature block, loads with both
features disabled, and keeps the old behaviour. The shipping MTP+RiRoPE model
can now be trained across multiple sessions.

## 2. Options

### (a) One fresh mixed run, MTP+RiRoPE from step 0 — **recommended**

Mixed shard: 208M general tokens + an agentic slice (default **4%**, ~8.7M
agentic tokens, i.e. the 1.7M unique corpus repeated ~5×).

Pros:

* Every token contributes to the *shipping* model; no discarded pretrain.
* Control tokens and agentic rendering are present from step 0, satisfying the
  feature-from-step-0 constraint.
* One model, one tokenizer, one checkpoint lineage.
* The agentic slice is small enough not to collapse general language, large
  enough that a seeded window sampler sees it in every 8M-token session
  (~4% of windows; ~320k agentic tokens per 8M-token run).

Cons:

* Resume requires the version 6 checkpoint from this branch; a run started on
  an older trainer still cannot cross a session with these features.
* Agentic data is repeated several times; watch overfitting on that slice.
* The 208M general shard may have been tokenized with a different 32k build;
  the mix script must refuse a tokenizer hash mismatch (see §4).

### (b) General pretrain first, then a fresh SFT run with MTP+RiRoPE — reject

Two separate fresh runs, two models:

1. general pretrain (no MTP/RiRoPE, or with them but then it is not the SFT
   model);
2. a *fresh* run on agentic data with MTP+RiRoPE.

The second run cannot gain MTP/RiRoPE by resuming the first (the feature must be
present from step 0), so the general weights are thrown away unless the SFT run
is itself long and mixed. Resume itself now works when both runs use the same
features. Cost is therefore **pretrain + SFT for one
shippable model**, and the SFT stage risks catastrophic forgetting of general
language (the runbook's retention rule exists for this). It is strictly more
compute than (a) for the same shipping artefact.

Keep (b) only as an **ablation** if someone wants a general-only baseline, not
as the shipping plan.

### (c) Other honest options

| option | verdict |
|---|---|
| **(c1)** another gate on the 6.7 MB agentic corpus only | Reject: ~120× repetition, overfits, no general language. The existing gate already proved the stack. |
| **(c2)** resume the existing 111M gate checkpoint for more steps | Reject: the gate model is agentic-only and cannot gain MTP/RiRoPE on resume. |
| **(c3)** general pretrain with MTP+RiRoPE, then resume on mixed/agentic data | **Available now**: version 6 persists MTP + RiRoPE, so this curriculum can run general first and agentic replay later, across weeks. Better than (a) for a full 208M pass. |
| **(c4)** shrink the model to fit more tokens | Reject: violates the pinned 111M shipping shape. |
| **(c5)** use CPU Kaggle sessions for data prep only | Do this regardless; CPU sessions have no weekly quota (`docs/kaggle-runbook.md`). |

## 3. Token / quota math

Measured gate rate: **460 tok/s** = 1.656M tokens/hour. Weekly quota is
~30 GPU-hours; **5.5 h remain this week**.

| item | tokens | wall time at 460 tok/s |
|---|---:|---:|
| gross 5.5 h | **9.11M** | 5.50 h |
| build + parity + data + export overhead [E] | 0 | **≈ 0.62 h** (37 min) |
| **net training this week** | **≈ 8.1M** | 4.88 h |
| 208M general shard, one pass | 208M | **125.6 h** ≈ 4.2 quota-weeks |
| 2B tokens (Chinchilla-ish 18 tok/param) | 2.0B | **1,208 h** ≈ 40 quota-weeks |

Sensitivity to seq-4096 throughput (the 460 figure was measured at seq 512):

| effective tok/s | net 4.88 h | note |
|---:|---:|---|
| 460 | 8.1M | same per-token cost as the gate |
| 300 | 5.3M | ~1.5× per-token cost from longer attention |
| 200 | 3.5M | pessimistic; kernel should stop at the budget, not fail |

The honest statement for this week: **a ~7.5–8M-token mixed run**, i.e.
0.07 tokens/param, with a falling train loss, a val curve on held-out general +
agentic text, and a checkpoint that proves the mixed pipeline. It will not be a
useful general assistant. The kernel defaults to `TRAIN_TOKENS=7,500,000` and a
5.5 h wall-clock budget, so it finishes cleanly if the rate holds and stops on
the last checkpoint if it does not.

## 4. Mixed-shard recipe

### 4.1 What `corpus build` can and cannot do [M]

* A plan accepts `sources: [...]`, so **multiple text/JSONL sources are
  supported** (`src/corpus/plan.rs:38-49`).
* `weight` is validated (`plan.rs:276`) and copied to the manifest
  (`build.rs:541`), but **never used when packing**. There is no controlled
  mix ratio.
* Packing is `no_cross_document` with `drop_partial_window`
  (`build.rs:18-19`): each document is truncated to a whole multiple of
  `seq_len`. Use `seq_len: 1` for a tokenizer/mix shard so nothing is dropped.
* A source is either a directory/file of text (`.jsonl`, `.md`, `.nix`, `.rs`,
  `.txt`) or an `hf`/`git` source. It **cannot read a pre-packed `*.bin`**, so
  the 208M shard cannot be one of the plan's sources.
* `jsonl_text` (`build.rs:706`) requires **every** line of a JSONL file to have
  a `text` field. One missing `text` drops the whole file as `jsonl_missing_text`.
  `scripts/agentic_corpus/generate.py` writes both `text` and `messages`
  records, so feeding `train.jsonl` directly to `corpus build` drops everything.
  The recipe filters to `text` records first (the 4 vision / 3 repo / 4 reject /
  4 code / 3 German chat records are lost; they are 18 of 542 records and do not
  carry any special token that the text templates do not already carry).

Conclusion: `corpus build` tokenizes the agentic **text** slice with the exact
0.2.0 tokenizer; `mix_and_pack.py` then assembles the final u16 shards.

### 4.2 Deterministic steps

```bash
# 0. build the trainer (the mix script itself is stdlib-only)
cargo build --release --bin ferrisres

# 1. regenerate the agentic corpus (same seed, same bytes)
python3 scripts/agentic_corpus/generate.py --out runs/frs-s-agentic-32k

# 2. keep only {"text": ...} records; corpus build needs one shape per file.
#    Train stays one JSONL document. Val is written as one .txt per record so
#    the builder's per-document hash split cannot put the whole val set in train.
python3 - <<'PY'
import json, pathlib, shutil
src = pathlib.Path("runs/frs-s-agentic-32k")
out = src / "train-text.jsonl"
kept = 0
with out.open("w") as fh:
    for line in (src / "train.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if "text" in rec:
            fh.write(json.dumps({"text": rec["text"]}, ensure_ascii=False,
                                sort_keys=True, separators=(",", ":")) + "\n")
            kept += 1
print(f"{out}: {kept} text records")
docs = src / "val-docs"
shutil.rmtree(docs, ignore_errors=True)
docs.mkdir()
n = 0
for line in (src / "val.jsonl").read_text().splitlines():
    rec = json.loads(line)
    if "text" in rec:
        (docs / f"{n:05d}.txt").write_text(rec["text"], encoding="utf-8")
        n += 1
print(f"{docs}: {n} val documents")
PY

# 3. tokenize with 0.2.0 through the corpus builder (seq_len 1 keeps all tokens)
#    (plan JSONs are written by the recipe script / kernel; see below)
target/release/ferrisres corpus build \
  --plan runs/frs-s-agentic-train-plan.json --out runs/frs-s-agentic-train-packed
target/release/ferrisres corpus build \
  --plan runs/frs-s-agentic-val-plan.json --out runs/frs-s-agentic-val-packed

# 4. mix general u16 + agentic u16, verify tokenizer hashes, write manifest
python3 scripts/agentic_corpus/mix_and_pack.py \
  --general-train /kaggle/input/ferrisres-corpus-208m-32k/shards/train-00000.bin \
  --agentic-train runs/frs-s-agentic-train-packed/shards/train-00000.bin \
  --agentic-val runs/frs-s-agentic-val-packed/shards/val-00000.bin \
  --tokenizer artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json \
  --vocab 32768 --agentic-fraction 0.04 --val-tokens 2000000 \
  --general-licence "SEE-DATASET-CARD" --agentic-licence AGPL-3.0-or-later \
  --name frs-s-mixed-208m-agentic --version 0.1.0 \
  --out runs/frs-s-mixed
# -> runs/frs-s-mixed/shards/train-00000.bin
# -> runs/frs-s-mixed/shards/val-00000.bin
# -> runs/frs-s-mixed/manifest.json + SHA256SUMS
```

The two plan files are the ones in `docs/research/111m-first-run-plan.md` §3.1,
with `seq_len: 1`, `tokenizer.kind: "bpe"`, `tokenizer.path:
"artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json"`, `licence:
"AGPL-3.0-or-later"`, `revision: "0.2.0"`, and:
train plan source `train-text.jsonl`, `split: {val: 0.0, heldout: 0.0}`;
val plan source the `val-docs/` directory, `split: {val: 0.999999, heldout: 0.0}`.
The per-record `.txt` val documents are deliberate: the builder splits by
document hash, and a single val document at `0.999999` could still land in train.

`mix_and_pack.py` refuses a tokenizer whose SHA-256 is not 0.2.0, refuses ids
outside `--vocab`, refuses an empty agentic slice, and records input file hashes,
token counts, licences, the mixing ratio, and output hashes in `manifest.json`.
It does **not** tokenize: tokenization must go through the Rust tokenizer so the
train/inference boundary is exact. The script is stdlib-only and deterministic
(no clock, no network, sorted JSON).

### 4.3 Validation shard

Validation uses the **first** `--val-windows` windows in token order, not random
windows (`src/training/validation.rs:29-47`). The mixed val shard is therefore
written as **agentic val first, then general val**, so the fixed windows include
both: roughly `ceil(agentic_val_tokens / seq_len)` agentic windows and the rest
general. If the 208M dataset has no `val-*.bin`, the script carves
`--val-tokens` (default 2M) from the end of the general train stream and removes
them from train. The trainer refuses a val shard that is the train shard by path
or SHA-256.

## 5. Kaggle kernel

`scripts/kaggle/frs_s_pretrain/`:

* pins `integrate/agentic-vision-perf` @ `7b27fca4c6c16922eb7c6d8a2dfe892007fb6aa8`;
* attaches `sectionme/ferrisres-corpus-208m-32k`;
* in-kernel, after the build and the 5/5 parity gate: regenerates the agentic
  corpus, filters to text, tokenizes it with 0.2.0 via `corpus build`, and mixes
  it with the general shards (same algorithm as `mix_and_pack.py`);
* trains `--device gpu --precision f32 --mtp-loss-weight 0.5
  --rirope-block-size 8 --chat-template agentic`, `seq 4096`, balanced batch
  probe 8→4→2→1, `--val-data` on the mixed val shard, checkpoint every 25 steps,
  and a 5.5 h total budget;
* writes `summary.json` and asserts finite loss that fell and a non-empty
  checkpoint. It never passes `--resume`; a later session can resume the
  version 6 checkpoint with the same MTP/RiRoPE spec.

A separate `frs_s_sft/` kernel is **not** part of the recommendation: option (b)
is rejected and the shipping path never trains a second model. An SFT ablation
that shares the features can now resume a version 6 checkpoint instead of
starting a second fresh model.

## 6. Gates and risks

| gate | pass condition | action on failure |
|---|---|---|
| build/parity | `gpu_train_parity` 5/5 on the T4; `train --help` has MTP/RiRoPE/tokens | abort, do not train |
| tokenizer | 0.2.0 SHA-256 matches, ids < 32768 | abort; a mismatched shard is not trainable |
| loss | finite, `first > last` over the logged steps | abort on NaN/inf/flat |
| val loss | present in `<output>.loss_curve.csv`, not byte-identical to train | abort; a rising val for two passes is a stop |
| throughput | report tokens/s and s/step; stop on budget | if < 50% of 460 tok/s, report and reduce seq/batch next run |
| checkpoint | `Checkpoint saved` line and file on disk | abort |
| overfitting on repeated agentic | train loss on agentic slices vs val agentic windows | keep agentic fraction ≤ ~5%; it is control-token exposure, not language |
| version lock | tokenizer SHA, model config, corpus manifest SHA recorded in summary | a changed tokenizer/config/corpus is a named refusal |
| resumability | version 6 checkpoint loads with stored MTP + RiRoPE; flags match exactly | do not start a second session from a pre-v6 MTP checkpoint |

## 7. Exact mixed-run command (as the kernel runs it)

```bash
ferrisres train \
  --data runs/frs-s-mixed/shards/train-00000.bin --data-format tokens --vocab 32768 \
  --chat-template agentic \
  --hidden-dim 768 --num-blocks 8 --block-size 1 \
  --heads 16 --kv-heads 1 --head-dim 48 --intermediate 2048 \
  --visits 2 --experts 2 --tie-embeddings \
  --precision f32 --mtp-loss-weight 0.5 --rirope-block-size 8 \
  --seq-len 4096 --batch-size 8 \
  --learning-rate 0.0003 --tokens 7500000 --seed 42 \
  --device gpu --checkpoint-every 25 --log-every 10 \
  --val-data runs/frs-s-mixed/shards/val-00000.bin \
  --val-every 50 --val-windows 32 \
  --target-params 111000000 \
  --output runs/20261207-frs-s-mixed/ckpt
```

`--tokenizer` is deliberately absent: it is refused with `--data-format tokens`
(`src/main.rs:1141`). `--resume` is absent only because this is the first run;
a later session can resume the version 6 checkpoint and omit `--mtp-loss-weight`
and `--rirope-block-size` (the stored values are reapplied).

## 8. Determinism and licensing

* Generator seed `20261207`, sorted inputs, sorted JSON keys, no clock/network.
* Mix script records SHA-256 of every input and output, token counts, the
  requested/realised agentic fraction, and both licences; no timestamps.
* Agentic records are AGPL-3.0-or-later (`docs/tokenizer-0.2.0.md`). The general
  shard's licence is whatever its dataset card says; pass it explicitly to the
  script. The script refuses to run without a licence string and never invents
  one.

## 9. Open questions / required code work

1. **Persist MTP and RiRoPE in the checkpoint header** — done in FRTRAIN1
   version 6 (`fix/mtp-rirope-resume`). The loader rebuilds `mtp` and restores
   `rope_reindex`; a mismatch between the stored spec and a repeated CLI flag is
   refused. Remaining limitation: MTP Adam moments are saved like any other
   tensor, but an old pre-v6 checkpoint cannot be upgraded to MTP in place.
2. **Actual seq-4096 throughput on a T4.** 460 tok/s was measured at seq 512;
   the kernel must measure and report the real number.
3. **Best agentic fraction.** 4% is a first estimate. Sweep {2%, 4%, 8%} on
   short runs once resumability is fixed.
4. **MTP weight.** 0.5 is the gate sanity value; sweep {0.1, 0.2, 0.5}.
5. **Tokenizer of the 208M shard.** Confirm it is the 0.2.0 BPE, not an earlier
   32k build. Ids are not interchangeable if the merges differ.
6. **Chat records.** `corpus build` drops `messages`-shaped agentic records.
   Either pre-render them to `text` with a renderer-identical tool or teach the
   builder to handle messages; today they are excluded by design in this recipe.
7. **Val composition.** The first-N-windows rule means val is mostly general.
   A second agentic-only val metric would be a better behaviour gate.
