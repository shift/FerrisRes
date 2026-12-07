# 111M real run — data strategy, mixed-shard recipe, and what 5.5 h can buy

Status: **decision, 2026-12-07; updated for FRTRAIN1 v6 and the pile-60k
re-tokenization.** Planning + scripts only; no training was run while writing
this. Facts marked **[M]** are measured from this worktree or the gate log;
**[E]** are estimates. Branch `plan/111m-real-run` now pins
`integrate/agentic-vision-perf` @
`7cce05b11fba17374b49eb8869b5d608642be8f1`, which persists MTP and RiRoPE in
the checkpoint (see §1.1).

> **Correction, 2026-12-07 [M].** The previously named general shard,
> `sectionme/ferrisres-corpus-208m-32k`, was packed with a **different** 32k
> tokenizer: sha256 `4a0e96ea…68bfcc`, **18** specials, vocab 32,768. The
> agentic model uses `frs-tokenizer-32k` **0.2.0**: sha256 `1e92eeeb…3e4424`,
> **33** specials. The ids are not interchangeable, so the 208M shard cannot
> be mixed with 0.2.0 agentic data and is **unusable for this run**. The
> general source is now `sectionme/ferrisres-pile-60k` → `corpus.txt`
> (327,696,043 bytes, 2026-11-28), re-tokenized with 0.2.0 in-run. See §1.2.

## 0. TL;DR

* **Recommendation: (a) one mixed packed shard** — ~82M-token general text
  (pile-60k `corpus.txt` re-tokenized with 0.2.0) plus a small, repeated
  agentic control-token slice — with
  `--mtp-loss-weight 0.5 --rirope-block-size 8` from step 0. The run is now
  **resumable across sessions** because the pinned v6 checkpoint stores MTP and
  RiRoPE; see §1.1 and §5.1.
* The 5.5 h left this week is **≈ 8.1M tokens after overhead** at the measured
  460 tok/s (9.1M gross). That is **a first real checkpoint and a proven mixed
  pipeline, not a shipping model** (0.073 tokens/param, ~10% of one pass over
  the ~82M-token general corpus); later sessions resume it and add tokens.
* **Do not attach `ferrisres-corpus-208m-32k`.** Its 18-special tokenizer hash
  (`4a0e96ea…68bfcc`) does not match 0.2.0 (`1e92eeeb…3e4424`, 33 specials),
  so its u16 ids are a different vocabulary. The kernel now refuses any input
  `tokenizer-32k/tokenizer.json` that is not 0.2.0.
* **Resolved in `7cce05b` [M]:** FRTRAIN1 version 6 writes the MTP loss weight
  and the full RiRoPE spec (kind, block size, anchor stride). `load_checkpoint`
  rebuilds the MTP module before reading `mtp.norm`/`mtp.proj` and calls
  `set_rope_reindex` before training. A resume inherits both specs; passing the
  same `--mtp-loss-weight 0.5 --rirope-block-size 8` is accepted, and a
  mismatch is refused by name (`src/training/train_loop.rs:723-790`).
* `ferrisres corpus build` **can** list multiple sources, but it cannot ingest
  a pre-packed `*.bin`; per-source `weight` is stored and never used; packing
  is `no_cross_document`; and a JSONL file with any line missing `text` is
  dropped **as a whole**, not line by line (`src/corpus/build.rs:706`). The
  mixed shard therefore has to be assembled at the u16 level by
  `scripts/agentic_corpus/mix_and_pack.py` after both streams are tokenized by
  the Rust builder with 0.2.0.

## 1. Evidence recap

| fact | value | source |
|---|---|---|
| gate model | 8 stored layers, FFN 2048, 2 experts top-1, visits 2, tied | `docs/research/111m-first-run-plan.md` |
| gate schedule | 977 steps × seq 512 × batch 4 = **2.0M tokens** | gate kernel / log |
| gate loss | **7.87 → 3.50** | gate log |
| gate throughput | **≈ 460 tok/s** | gate log |
| gate parity | **5/5** incl. MTP and RiRoPE | gate log |
| agentic corpus | ~6.7 MB, ~**1.7M unique tokens** | `docs/tokenizer-0.2.0.md` |
| general source | `sectionme/ferrisres-pile-60k` → `corpus.txt`, **327,696,043 bytes**, expected **~82M tokens** after 0.2.0 tokenization [E] | kernel `dataset_sources` |
| general shard (rejected) | `sectionme/ferrisres-corpus-208m-32k`, tokenizer sha `4a0e96ea…68bfcc`, **18 specials** — **incompatible** | inspection [M] |
| tokenizer | `frs-tokenizer-32k` **0.2.0**, sha `1e92eeeb…3e4424`, 33 specials | `docs/tokenizer-0.2.0.md` |

The agentic corpus is a control-token and behaviour sample, not a language
corpus. Repeating it 120× (the old 200M schedule) teaches the loop but destroys
general language. The general text supplies language; the agentic slice supplies
`<plan>`, `<step>`, `<done>`, `<tool_call>`, `<quarantine>`, `<withhold>` and the
`agentic` chat rendering from step 0, which is mandatory because MTP/RiRoPE
cannot be added later.

### 1.2 Why the packed 208M shard is unusable

Two 32k tokenizers with the same nominal vocab size are still two different
vocabularies:

| property | `ferrisres-corpus-208m-32k` | `frs-tokenizer-32k` 0.2.0 |
|---|---|---|
| `tokenizer.json` sha256 | `4a0e96eae450df12d69892534089881fdce26d6bd45d6f9400f12e3a9768bfcc` | `1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424` |
| special tokens | **18** | **33** |
| vocab size | 32,768 | 32,768 |
| specials beyond 0.1.0 | — | `<plan>`, `<step>`, `<reasoning>`, `<done>`, `<delegate>`, `<tool_call>`, `<quarantine>`, `<withhold>`, … |

The 18-special build predates the agentic specials. Even where both builds map
an id into `0..32768`, the id does not denote the same merge, so concatenating
the two streams would train the model on a silently corrupted vocabulary.
The mix script and the kernel therefore reject the 208M shard by tokenizer hash
rather than trying to use it. Re-tokenizing `pile-60k/corpus.txt` with 0.2.0 is
the only compatible path.

A note on **seq_len** in the re-tokenization plan: `corpus.txt` is one
document, and the builder truncates each document to a whole multiple of the
plan's `seq_len` (`src/corpus/build.rs:466-479`). Use **`seq_len: 4096`** — the
same window as training — so the single document becomes a whole number of
4,096-token windows and at most 4,095 trailing tokens are dropped (~0.005% of
~82M). `seq_len: 1` also keeps every token, but it is a tokenizer-plan
convention that only makes sense with many small documents; 4096 matches the
train window and is the honest choice for one big file. At ~82M tokens the
build still fits comfortably in a Kaggle CPU/GPU session's RAM.

### 1.1 A v6 checkpoint carries the fresh-run-only features

`--mtp-loss-weight` and `--rirope-block-size` still cannot be *added* to a
checkpoint that was trained without them, but since FRTRAIN1 v6 they **survive
`--resume`**:

* Header: after the block config, v6 writes `mtp_present u32` (+ `loss_weight
  f32` when present) and `rirope_present u32` (+ `kind u32`, `block_size u64`,
  `anchor_present u32`, `anchor_stride u64` when present)
  (`src/training/train_loop.rs:861-920`).
* Loader: `load_checkpoint` reads that block, calls `model.set_mtp(...)` and
  `model.set_rope_reindex(...)` **before** `tensors_mut()`, so the saved
  `mtp.norm`/`mtp.proj` tensors have a home and the block-local phase geometry
  is restored (`train_loop.rs:1040-1103`).
* Reconcile: `ensure_checkpoint_features` (`train_loop.rs:723`) allows a
  matching flag, allows omitting the flags (inherit the stored spec), and
  refuses a mismatch or a request to enable a feature the checkpoint lacks.
  Both CPU and GPU paths call it (`gpu_train_loop.rs:83`).

So the shipping MTP+RiRoPE model can be trained in **multiple sessions**: start
fresh once, then resume each week. The kernel omits the two feature flags on
resume, which also handles a stored `anchor_stride` that the CLI's
`--rirope-block-size` alone could not reproduce.

An older version 1–5 checkpoint still loads with both features disabled; the
kernel refuses to use such a file as a resume source for this run because that
would silently drop MTP/RiRoPE.

## 2. Options

### (a) One fresh mixed run, MTP+RiRoPE from step 0 — **recommended**

Mixed shard: ~82M general tokens (pile-60k `corpus.txt` re-tokenized with 0.2.0)
+ an agentic slice (default **4%**, ~3.3M agentic tokens, i.e. the 1.7M unique
corpus repeated ~2×; the realised fraction is computed on the general train
tokens actually packed).

Pros:

* Every token contributes to the *shipping* model; no discarded pretrain.
* Control tokens and agentic rendering are present from step 0, satisfying the
  fresh-run constraint.
* One model, one tokenizer, one checkpoint lineage, and the general ids are
  produced by the same 0.2.0 tokenizer as inference.
* The agentic slice is small enough not to collapse general language, large
  enough that a seeded window sampler sees it in every 8M-token session
  (~4% of windows; ~320k agentic tokens per 8M-token run, ~0.19 of one unique
  pass, so overfitting risk is low this week).

Cons:

* Resumable across sessions via v6 checkpoints, so the ~82M-token general
  corpus can be completed over several quota weeks without restarting or losing
  MTP/RiRoPE.
* Agentic data is repeated several times over a full pass; watch overfitting on
  that slice.
* Re-tokenizing 327.7 MB in the kernel costs build time [E] (~10–20 min CPU,
  included in the overhead reserve); there is no pre-packed 0.2.0 shard yet.
  Once one exists, prefer it and keep this as the reproducible fallback.

### (b) General pretrain first, then a fresh SFT run with MTP+RiRoPE — reject

Two separate fresh runs, two models:

1. general pretrain (no MTP/RiRoPE, or with them but then it is not the SFT
   model);
2. a *fresh* run on agentic data with MTP+RiRoPE.

The second run cannot resume the first (fresh-only flags; and an MTP
checkpoint cannot gain features it never had), so the general weights are
thrown away unless the SFT run is itself long and mixed. Cost is therefore **pretrain + SFT for one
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
| **(c3)** general pretrain with MTP+RiRoPE, then resume on mixed/agentic data | **Best medium-term path**, now unblocked by v6: one fresh MTP+RiRoPE run, then `--resume` for later data stages. The kernel still recommends the mixed stream for the first run so control tokens are present from step 0. |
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
| pile-60k, one pass (~82M tokens) [E] | 82M | **≈ 49.5 h** ≈ 1.65 quota-weeks |
| 2B tokens (Chinchilla-ish 18 tok/param) | 2.0B | **1,208 h** ≈ 40 quota-weeks |

The ~82M figure is an **estimate until the kernel tokenizes the file**: 327.7 MB
× **~0.25 tokens/byte** ≈ 82M. 0.2.0 measured 0.2360 tokens/byte on English
prose, 0.2852 on Rust, and 0.2964 on JSON (`docs/tokenizer-0.2.0.md`); the Pile
mix is denser than prose, so 0.24–0.26 → **~78.6–85.2M tokens**. The kernel
records the exact `tokens_by_split.train` from the build manifest and the
measured tokens/byte in `summary.json`; only the plan uses the estimate.

What 8.1M net tokens buys this week: **0.073 tokens/param**, about **9.9% of one
pass** over the ~82M-token general corpus, and ~324k agentic tokens (4% slice).
That is a first real checkpoint with a falling train loss and a held-out val
curve — not a useful assistant. It is enough to prove the re-tokenized 0.2.0
pipeline, the mixed stream, and the v6 resume lineage; later sessions continue
the same pass.

Sensitivity to seq-4096 throughput (the 460 figure was measured at seq 512):

| effective tok/s | net 4.88 h | note |
|---:|---:|---|
| 460 | 8.1M | same per-token cost as the gate |
| 300 | 5.3M | ~1.5× per-token cost from longer attention |
| 200 | 3.5M | pessimistic; kernel should stop at the budget, not fail |

The honest statement for this week: **a ~7.5–8M-token mixed run** (a first
session, or the next resumed slice), i.e.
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
  `seq_len`. For the agentic shard use `seq_len: 1` so nothing is dropped; for
  the one-file general corpus use `seq_len: 4096` (see §1.2).
* A source is either a directory/file of text (`.jsonl`, `.md`, `.nix`, `.rs`,
  `.txt`) or an `hf`/`git` source. It **cannot read a pre-packed `*.bin`**, so
  a pre-packed shard can only be mixed later, never listed as a plan source.
  `corpus.txt` is read as one `.txt` document.
* `jsonl_text` (`build.rs:706`) requires **every** line of a JSONL file to have
  a `text` field. One missing `text` drops the whole file as `jsonl_missing_text`.
  `scripts/agentic_corpus/generate.py` writes both `text` and `messages`
  records, so feeding `train.jsonl` directly to `corpus build` drops everything.
  The recipe filters to `text` records first (the 4 vision / 3 repo / 4 reject /
  4 code / 3 German chat records are lost; they are 18 of 542 records and do not
  carry any special token that the text templates do not already carry).

Conclusion: `corpus build` tokenizes **both** streams with the exact 0.2.0
tokenizer — the general `corpus.txt` at `seq_len: 4096` and the agentic text
slice at `seq_len: 1`; `mix_and_pack.py` then assembles the final u16 shards.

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

# 3. tokenize the agentic text with 0.2.0 (seq_len 1 keeps all tokens)
#    (plan JSONs are written by the recipe script / kernel; see below)
target/release/ferrisres corpus build \
  --plan runs/frs-s-agentic-train-plan.json --out runs/frs-s-agentic-train-packed
target/release/ferrisres corpus build \
  --plan runs/frs-s-agentic-val-plan.json --out runs/frs-s-agentic-val-packed

# 4. re-tokenize the general text with 0.2.0. corpus.txt is one document; use
#    seq_len 4096 so it becomes whole training windows. This is the step that
#    replaces the incompatible 208M shard.
#    plan: {name, version, seq_len: 4096, seed: 20261207,
#           tokenizer: {kind: "bpe", path: ".../0.2.0/tokenizer.json"},
#           sources: [{id: "pile-60k", kind: "local",
#                      path: "/kaggle/input/ferrisres-pile-60k/corpus.txt",
#                      licence: "SEE-DATASET-CARD", revision: "2026-11-28",
#                      weight: 1.0}],
#           split: {val: 0.0, heldout: 0.0}}
target/release/ferrisres corpus build \
  --plan runs/frs-s-general-32k/general-plan.json --out runs/frs-s-general-32k/packed

# 5. mix general u16 + agentic u16, verify tokenizer hashes, write manifest
python3 scripts/agentic_corpus/mix_and_pack.py \
  --general-train runs/frs-s-general-32k/packed/shards/train-00000.bin \
  --agentic-train runs/frs-s-agentic-train-packed/shards/train-00000.bin \
  --agentic-val runs/frs-s-agentic-val-packed/shards/val-00000.bin \
  --tokenizer artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json \
  --vocab 32768 --agentic-fraction 0.04 --val-tokens 2000000 \
  --general-licence "SEE-DATASET-CARD" --agentic-licence AGPL-3.0-or-later \
  --name frs-s-mixed-pile60k-agentic --version 0.1.0 \
  --out runs/frs-s-mixed
# -> runs/frs-s-mixed/shards/train-00000.bin
# -> runs/frs-s-mixed/shards/val-00000.bin
# -> runs/frs-s-mixed/manifest.json + SHA256SUMS
```

The agentic plan files are the ones in `docs/research/111m-first-run-plan.md`
§3.1, with `seq_len: 1`, `tokenizer.kind: "bpe"`, `tokenizer.path:
"artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json"`, `licence:
"AGPL-3.0-or-later"`, `revision: "0.2.0"`, and:
train plan source `train-text.jsonl`, `split: {val: 0.0, heldout: 0.0}`;
val plan source the `val-docs/` directory, `split: {val: 0.999999, heldout: 0.0}`.
The per-record `.txt` val documents are deliberate: the builder splits by
document hash, and a single val document at `0.999999` could still land in train.

The general plan has the same schema (`src/corpus/plan.rs:38-49`), a single
local `.txt` source, `seq_len: 4096`, `split: {val: 0.0, heldout: 0.0}`, and the
dataset-card licence (pass `GENERAL_LICENCE` through; never invent one). The
kernel reads `tokens_by_split.train` from the build manifest and records the
measured tokens/byte next to the 0.25 estimate.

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
general. The general shard has no separate val stream, so the script carves
`--val-tokens` (default 2M) from the end of the general train stream and removes
them from train. The trainer refuses a val shard that is the train shard by path
or SHA-256.

## 5. Kaggle kernel

`scripts/kaggle/frs_s_pretrain/`:

* pins `integrate/agentic-vision-perf` @
  `7cce05b11fba17374b49eb8869b5d608642be8f1` (FRTRAIN1 v6) and keeps the strict
  `rev-parse HEAD == EXPECTED_COMMIT` check;
* attaches `sectionme/ferrisres-pile-60k` (raw `corpus.txt`, no pre-packed
  shard) and **no** other corpus dataset;
* before using any input, asserts that every `tokenizer-32k/tokenizer.json` (and
  any `tokenizer.json`) under `/kaggle/input` hashes to 0.2.0, and fails with a
  clear message that names the offending dataset path otherwise. This is how the
  18-special `ferrisres-corpus-208m-32k` is rejected defensively even if it is
  attached by mistake;
* looks for a prior checkpoint under `FERRISRES_RESUME_CKPT` (or
  `/kaggle/input/**/frs-s-pretrain*.ckpt`). If it is a v6 checkpoint with both
  MTP and RiRoPE, the run passes `--resume <path>` and **omits**
  `--mtp-loss-weight/--rirope-block-size`, so the trainer inherits the exact
  stored specs. A pre-v6 or feature-less checkpoint is logged and ignored
  (fresh path) rather than silently dropping the shipping features;
* in-kernel, after the build and the 5/5 parity gate: regenerates the agentic
  corpus, filters to text, tokenizes it with 0.2.0 via `corpus build`, then
  tokenizes the general `corpus.txt` with 0.2.0 via `corpus build` at
  `seq_len 4096`, and finally invokes `scripts/agentic_corpus/mix_and_pack.py`
  to assemble the mixed u16 train/val shards. Both tokenization steps go through
  the Rust builder, and the mix script re-checks the tokenizer hash. The recipe
  is deterministic, so a resumed session trains on the same token stream;
* trains `--device gpu --precision f32 --chat-template agentic` (fresh: adds
  `--mtp-loss-weight 0.5 --rirope-block-size 8`; resume: inherits them), `seq
  4096`, balanced batch probe 8→4→2→1, `--val-data` on the mixed val shard,
  checkpoint every 25 steps, and a 5.5 h total budget;
* writes `summary.json` with `general_source`, `retokenized_with_0_2_0: true`,
  `estimated_general_tokens`, `measured_general_tokens`/tokens-per-byte,
  `resumed_from`, `resume_source`, `checkpoint_path`,
  `effective_mtp_loss_weight`, `effective_rirope`, and `v6_features_preserved`;
  asserts finite loss that fell and a non-empty checkpoint whose header still
  carries both features when resuming;
* best-effort publishes the final checkpoint as a new version of
  `sectionme/ferrisres-frs-s-pretrain-ckpt` when Kaggle credentials and the
  `kaggle` CLI are present; otherwise it logs the exact commands (see §5.1).

A separate `frs_s_sft/` kernel is **not** part of the recommendation: option (b)
is rejected and the shipping path never trains a second model.

### 5.1 Checkpoint upload and cross-session restore

The kernel never fails because an upload could not be attempted. At the end of
a successful run it copies `frs-s-pretrain.ckpt` + the summary into
`/kaggle/working/frs-s-ckpt-dataset/` with a `dataset-metadata.json`. If
`KAGGLE_USERNAME` + `KAGGLE_KEY` (or `~/.kaggle/kaggle.json`) and the `kaggle`
CLI exist, it tries `kaggle datasets version`; on the first run, a failed
version falls back to `kaggle datasets create`.

Exact commands (run locally after downloading the kernel output, or in a kernel
with API credentials):

```bash
# one-time: create the private checkpoint dataset
mkdir -p frs-s-ckpt-dataset
cp frs-s-pretrain.ckpt frs-s-pretrain-summary.json frs-s-ckpt-dataset/
cat > frs-s-ckpt-dataset/dataset-metadata.json <<'JSON'
{
  "title": "FerrisRes frs s pretrain checkpoint",
  "id": "sectionme/ferrisres-frs-s-pretrain-ckpt",
  "licenses": [{"name": "other"}]
}
JSON
kaggle datasets create -p frs-s-ckpt-dataset --dir-mode zip

# every later session: publish the newest checkpoint as a new version
kaggle datasets version -p frs-s-ckpt-dataset \
  -m "frs-s pretrain step <N>" --dir-mode zip
```

Restore for the next kernel session, in order of preference:

1. Attach `sectionme/ferrisres-frs-s-pretrain-ckpt` to the kernel. The script
   finds `/kaggle/input/**/frs-s-pretrain*.ckpt` automatically.
2. Attach it under a custom mount and set
   `FERRISRES_RESUME_CKPT=/kaggle/input/<dataset>/frs-s-pretrain.ckpt`.
3. Download and upload the file into the kernel's working directory, then set
   the same env var to that path.

Restore/upload commands:

```bash
kaggle datasets download sectionme/ferrisres-frs-s-pretrain-ckpt \
  -p frs-s-ckpt-restore --unzip
export FERRISRES_RESUME_CKPT="$PWD/frs-s-ckpt-restore/frs-s-pretrain.ckpt"
```

The checkpoint dataset is deliberately **not** in `kernel-metadata.json`'s
`dataset_sources`: it does not exist before the first run, and a missing source
would block that run. Attach it when resuming.


## 6. Gates and risks

| gate | pass condition | action on failure |
|---|---|---|
| build/parity | `gpu_train_parity` 5/5 on the T4; `train --help` has MTP/RiRoPE/tokens | abort, do not train |
| tokenizer | 0.2.0 SHA-256 matches for the built tokenizer and **every** input `tokenizer-32k/tokenizer.json`; ids < 32768 | abort; a mismatched shard is not trainable |
| loss | finite, `first > last` over the logged steps | abort on NaN/inf/flat |
| val loss | present in `<output>.loss_curve.csv`, not byte-identical to train | abort; a rising val for two passes is a stop |
| throughput | report tokens/s and s/step; stop on budget | if < 50% of 460 tok/s, report and reduce seq/batch next run |
| checkpoint | `Checkpoint saved` line and file on disk | abort |
| overfitting on repeated agentic | train loss on agentic slices vs val agentic windows | keep agentic fraction ≤ ~5%; it is control-token exposure, not language |
| version lock | tokenizer SHA, model config, corpus manifest SHA recorded in summary | a changed tokenizer/config/corpus is a named refusal |
| resumability | resume source is FRTRAIN1 v6 with both MTP and RiRoPE; output header still has both and the summary records `resumed_from` | kernel ignores the source and starts fresh (logged) if it predates v6 or lacks a feature; aborts if a resumed output loses them |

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
(`src/main.rs:1141`). A **fresh** run passes
`--mtp-loss-weight 0.5 --rirope-block-size 8`. A **resumed** run replaces those
two flags with `--resume <checkpoint>`; MTP and RiRoPE are inherited from the
v6 header, which is what allows the ~82M-token general corpus to be completed
across sessions.

## 8. Determinism and licensing

* Generator seed `20261207`, sorted inputs, sorted JSON keys, no clock/network.
* Mix script records SHA-256 of every input and output, token counts, the
  requested/realised agentic fraction, and both licences; no timestamps.
* Agentic records are AGPL-3.0-or-later (`docs/tokenizer-0.2.0.md`). The general
  shard's licence is whatever its dataset card says; pass it explicitly to the
  script. The script refuses to run without a licence string and never invents
  one.

## 9. Open questions / required code work

1. **~~Persist MTP and RiRoPE in the checkpoint header~~ — done in `7cce05b`
   (FRTRAIN1 v6).** The loader rebuilds `mtp` and restores `rope_reindex`; the
   kernel resumes with the stored specs and asserts both survive.
2. **Actual seq-4096 throughput on a T4.** 460 tok/s was measured at seq 512;
   the kernel must measure and report the real number.
3. **Best agentic fraction.** 4% is a first estimate. Sweep {2%, 4%, 8%} on
   short runs; v6 makes the resumed lineage safe to extend.
4. **MTP weight.** 0.5 is the gate sanity value; sweep {0.1, 0.2, 0.5}.
5. **~~Tokenizer of the 208M shard~~ — resolved: incompatible.** The packed
   208M shard uses an **18-special** tokenizer (sha `4a0e96ea…68bfcc`), not
   0.2.0 (33 specials, `1e92eeeb…3e4424`), so it is not used. General text is
   re-tokenized from `pile-60k/corpus.txt` with 0.2.0. Re-check the hash of any
   future pre-packed shard before attaching it; the kernel now enforces this.
6. **Chat records.** `corpus build` drops `messages`-shaped agentic records.
   Either pre-render them to `text` with a renderer-identical tool or teach the
   builder to handle messages; today they are excluded by design in this recipe.
7. **Val composition.** The first-N-windows rule means val is mostly general.
   A second agentic-only val metric would be a better behaviour gate.
