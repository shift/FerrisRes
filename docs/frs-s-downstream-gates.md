# frs-s downstream gates: M1.4 export/coherence and M2.5 step benchmark

Status: **2026-12-31. M1.4 is partially met; M2.5 is measured on the same
checkpoint at the production seq-4096 shape on a Kaggle T4, and at seq 2048
locally.**

The M1.4 export/coherence work and local M2.5 check used the release binary
built from `main` at `747643b3c99149865629a39fd8db30e700096b18` (the merge of PR
#293, after the MTP GGUF export fix):

```bash
nix develop --command cargo build --release --bin ferrisres
# target/release/ferrisres
# sha256 6bf495b9e4f2ac41be9c9283b3b15a88fa6503683a57f524cb76e63c2e136216
```

Input checkpoint: the final step-17523 campaign checkpoint, original sha256
`949e9c12694b395c48714bc3b2cf8f5f3710039750d5f7a12d9a973b1151f401`
(FRTRAIN1 v7, `step=17523`, `world_size=2`, `mtp_loss_weight=0.5`, precision
f32, 110,729,480 base parameters / 111,910,664 with the MTP head).

## M1.4 — ternary export and coherence

### Export and load

`ferrisres export --checkpoint <ckpt> --format gguf --quant ternary
--tokenizer artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json` produced:

| artefact | bytes | sha256 | tensors |
|---|---:|---|---:|
| trained step-17523 | 31,757,248 | `a670ed723ad35b9d4ec5aa6c4cd1cf346e31272579614e16604b80e14495ab16` | 142 (91 ternary, 51 f32) |
| random-init same config | 31,757,216 | `5759633935c074d9539e196255da57e72a1c99edb14aeefea03970358cd4c36e` | 142 (91 ternary, 51 f32) |

Both are inside the ~36 MB budget and include the preserved MTP tensors
(`ferrisres.mtp.norm`, `ferrisres.mtp.proj`, `ferrisres.mtp_present`,
`ferrisres.mtp_loss_weight`). The tokenizer metadata records
`frs-tokenizer-32k` 0.2.0, sha256
`1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424`.

`ferrisres infer` loaded both ternary GGUF files and generated from them on CPU;
there is no load or decode failure.

### Held-out NLL / perplexity

Because `ferrisres evaluate` accepts native safetensors/`FRTRAIN1` checkpoints
and not GGUF, the held-out scores were measured on f32 safetensors exports of
the same two checkpoints. The slice was `docs/architecture.md` (901 tokens, 900
scored), seq 128, CPU, using the release `evaluate` command:

| checkpoint | mean NLL | perplexity |
|---|---:|---:|
| trained step-17523 | **6.782885** | **882.611503** |
| random-init, same config | 10.514545 | 36,847.574001 |

The trained checkpoint has lower held-out NLL by 3.731660 nats and ~41.7× lower
perplexity than the random-init baseline. The random-init baseline was exported
from a same-config checkpoint produced by one `train` step at learning rate 0
(`params_changed=false`; step 1 in the file header).

### Fixed prompt set — and why the coherence sub-gate is not met

Greedy generation (`--temperature 0 --top-k 1 --template raw
--no-default-persona --max-tokens 32 --device cpu`) on the ternary GGUF files
shows that the trained checkpoint is still in a degenerate, repetitive regime:

| prompt | trained step-17523 completion (trimmed) | random-init completion (trimmed) |
|---|---|---|
| `The capital of France is` | repeated ` t` | `fuelfuelfuel ODC bedeutet…` (gibberish) |
| `The quick brown fox jumps over the lazy` | repeated `ely` | ` processesMverrorspawnspawn…` (gibberish) |
| `Once upon a time, there was a` | repeated `nment` | `granQchopframejection…` (gibberish) |
| `In a distant future, the city of` | repeated `ied` | `DiffProber URIrequire…` (gibberish) |

The table is a verbatim trim of each 32-token greedy token stream. The trained
model beats random-init on held-out NLL and is not identical to it, but **it
does not answer any of the fixed prompts coherently**. M1.4 is therefore only
partially met: export, size, load, and the held-out perplexity comparison pass;
the coherence requirement does not.

This matches the campaign's budget: ~143M rank-sum tokens at step 17,523 is far
below a useful training budget for a 111M model, and the campaign status already
recorded the checkpoint as weakly trained. No claim of a coherent frs-s model is
made here.

## M2.5 — s/step at the real shape, before vs after, on the same checkpoint

The final checkpoint is a `world_size=2` FRTRAIN1 v7 file with `max_seq=4096`.
For single-adapter measurement it was copied and only header metadata was
normalized, leaving the step, tensor values, and Adam state unchanged:

- **T4 seq 4096:** only the trailing `world_size` u64 was changed 2 → 1;
  `max_seq` already matched the production seq 4096. Normalized sha256:
  `f3b37c08cc1b265221965ef91e9ebdf5e2b06ba4415ccd9fa2b7002be99a15a4`.
- **Local HD 530 seq 2048:** `world_size` 2 → 1 and `max_seq` 4096 → 2048.
  `cmp -l` against the original reports exactly two changed bytes. Normalized
  sha256: `8e2f9c5ce8ac1d57ba55382d31130ae7c72a15f92b75591e6d0dc3c330425799`.

Both measurements used the source checkpoint sha256
`949e9c12694b395c48714bc3b2cf8f5f3710039750d5f7a12d9a973b1151f401`, one
`ferrisres train --resume` step at `--batch-size 1 --learning-rate 0`, and the
real model shape (hidden 768, 8 stored layers, 16 heads, 1 KV head, head_dim
48, intermediate 2048, visits 2, experts 2, tied embeddings, vocab 32768, MTP
present):

```bash
FERRISRES_ATTN_TILED=0|1 \
  ferrisres train --resume <normalized-ckpt> \
  --data <u16-token-shard> --data-format tokens --vocab 32768 \
  --hidden-dim 768 --num-blocks 8 --block-size 1 --heads 16 --kv-heads 1 \
  --head-dim 48 --intermediate 2048 --visits 2 --experts 2 --tie-embeddings \
  --precision f32 --seq-len <2048|4096> --batch-size 1 --learning-rate 0 \
  --tokens <2048|4096> --seed 42 --checkpoint-every 0 --log-every 1 --device gpu
```

### T4, production seq 4096

On 2026-12-31, kernel
`sectionme/ferrisres-frs-s-m2-5-seq4096-checkpoint-bench` attached the existing
campaign checkpoint dataset, verified the source sha256, built the release
binary from `main` at
`93ad0e61aacb214eadf6e52891701931c7c409f0` (a docs-only merge on top of
`747643b3`, so the code is identical) with Kaggle `rustc 1.101.0`, and ran
`cargo build --release --bin ferrisres` (binary sha256
`ceb3ae1e18cee6450b7599d348385331e1acc79b1207e83bef96dc686ec6a2de`). Both arms
ran on one Tesla T4 Vulkan adapter (`max_buffer=4,292,870,144`) with the same
deterministic u16 token shard (16,384 tokens, sha256
`344c14c27eff18f5b8cb714480a7fcf4518131d409cf3fc3d11d10dbe94b5b4f`). Visit
checkpointing was enabled at seq 4096. Both arms started at step 17523, reached
step 17524, reported the same loss `11.734490`, and reported
`params_changed=false` (lr 0). One step each:

| path | total s/step | forward | backward | Adam | tokens/s |
|---|---:|---:|---:|---:|---:|
| before: `FERRISRES_ATTN_TILED=0` (row attention) | **21.024** | 4.385 s | 16.597 s | 0.041 s | 194.82 |
| after: `FERRISRES_ATTN_TILED=1` (tiled attention) | **12.345** | 2.407 s | 9.895 s | 0.042 s | 331.80 |

Same-checkpoint T4 seq-4096 speedup: **1.70× total** (1.82× forward, 1.68×
backward). `accumulate` and `reset` were < 1 ms; precision is f32, so the
ternary refresh columns are zero by construction. This is a single-step lr-0
measurement on one adapter, not a steady-state average and not a two-rank run.
Evidence: `m25-seq4096-summary.json` sha256
`78ce827155823f145cd04c2b0756b6bf479d487a6793fb6c3b747e63b369c333`;
logs `m25-row-seq4096.log` sha256
`b0faaf8da01bb4025507935d062f176020f5b9f3df4237288a174e2f4fe3abeb` and
`m25-tiled-seq4096.log` sha256
`3f8d08cdd96d56596873a98685803ddbbe194c0c27e19446db7d702b8e7a1a0c`.

### Local HD 530, seq 2048

The same command at `--seq-len 2048 --tokens 2048` on the local Intel HD 530
Vulkan adapter:

| path | total s/step | forward | backward | Adam | tokens/s |
|---|---:|---:|---:|---:|---:|
| before: `FERRISRES_ATTN_TILED=0` (row attention) | **211.971** | 25.094 s | 186.177 s | 0.695 s | 9.66 |
| after: `FERRISRES_ATTN_TILED=1` (tiled attention) | **80.192** | 21.397 s | 58.174 s | 0.620 s | 25.54 |

Both arms reported the same loss `11.775414` and `params_changed=false`.
Speedup: **2.64× total** (3.20× backward, 1.17× forward). `accumulate` and
`reset` were < 2 ms.

### Scope of the seq-4096 result

At `--seq-len 4096` on the local HD 530, the tiled run lost the Vulkan device
after ~6.5 minutes (`Error in Device::poll: Validation Error / Parent device is
lost`), so the local comparison is at seq 2048. The production seq-4096
same-checkpoint measurement is the T4 run above.

For context only, an earlier T4 seq-4096 A/B on the synthetic benchmark model
(not this checkpoint) measured a 2.03× step speedup (25.124 s → 12.357 s over
three interleaved repetitions), and the campaign sessions observed ~26–27 s/step
in the pre-tiled early sessions versus ~14 s/step (wall average including
uploads/validation) after `FERRISRES_ATTN_TILED=1` was enabled. Those are not
substitutes for the same-checkpoint seq-4096 measurement and are not reported
as one.
