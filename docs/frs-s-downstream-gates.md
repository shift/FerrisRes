# frs-s downstream gates: M1.4 export/coherence and M2.5 step benchmark

Status: **2026-12-31. M1.4 is partially met; M2.5 has a same-checkpoint local
measurement, with the seq-4096 T4 run not repeated on the checkpoint.**

Both gates were evaluated with the release binary built from `main` at
`747643b3c99149865629a39fd8db30e700096b18` (the merge of PR #293, after the MTP
GGUF export fix):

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

The final checkpoint is a `world_size=2` FRTRAIN1 file. For a single local
Vulkan adapter it was copied and only two header metadata fields were
normalized: `world_size` 2 → 1 and `max_seq` 4096 → 2048. `cmp -l` against the
original reports exactly two changed bytes; the step, tensor values, and Adam
state are unchanged. Normalized sha256:
`8e2f9c5ce8ac1d57ba55382d31130ae7c72a15f92b75591e6d0dc3c330425799`.

The release `ferrisres train --resume` command ran one step (`--tokens 2048`,
`--batch-size 1`, `--seq-len 2048`, `--learning-rate 0`) at the real model shape
(hidden 768, 8 stored layers, 16 heads, 1 KV head, head_dim 48, intermediate
2048, visits 2, experts 2, tied embeddings, vocab 32768, MTP present) on the
local Intel HD 530 / Vulkan adapter:

```bash
FERRISRES_ATTN_TILED=0|1 \
  target/release/ferrisres train --resume <normalized-ckpt> \
  --data <u16-token-shard> --data-format tokens --vocab 32768 \
  --hidden-dim 768 --num-blocks 8 --block-size 1 --heads 16 --kv-heads 1 \
  --head-dim 48 --intermediate 2048 --visits 2 --experts 2 --tie-embeddings \
  --precision f32 --seq-len 2048 --batch-size 1 --learning-rate 0 \
  --tokens 2048 --seed 42 --checkpoint-every 0 --log-every 1 --device gpu
```

Both arms started at step 17523, reached step 17524, reported the same loss
`11.775414`, and reported `params_changed=false` (lr 0). One step each:

| path | total s/step | forward | backward | Adam | tokens/s |
|---|---:|---:|---:|---:|---:|
| before: `FERRISRES_ATTN_TILED=0` (row attention) | **211.971** | 25.094 s | 186.177 s | 0.695 s | 9.66 |
| after: `FERRISRES_ATTN_TILED=1` (tiled attention) | **80.192** | 21.397 s | 58.174 s | 0.620 s | 25.54 |

Same-checkpoint speedup: **2.64× total** (3.20× backward, 1.17× forward).
`accumulate` and `reset` were < 2 ms; precision is f32, so the ternary refresh
columns are zero by construction. These are local single-step HD 530 numbers,
not T4 training numbers and not a steady-state average.

### Limit on the seq-4096 claim

At `--seq-len 4096` on the local HD 530, the tiled run lost the Vulkan device
after ~6.5 minutes (`Error in Device::poll: Validation Error / Parent device is
lost`), so the local same-checkpoint comparison is at seq 2048 rather than the
campaign's production seq 4096. The Kaggle T4 quota is exhausted until
2027-01-02, so the same-checkpoint seq-4096 before/after remains unmeasured.

For context only, an earlier T4 seq-4096 A/B on the synthetic benchmark model
(not this checkpoint) measured a 2.03× step speedup (25.124 s → 12.357 s over
three interleaved repetitions), and the campaign sessions observed ~26–27 s/step
in the pre-tiled early sessions versus ~14 s/step (wall average including
uploads/validation) after `FERRISRES_ATTN_TILED=1` was enabled. Those are not
substitutes for the same-checkpoint seq-4096 gate and are not reported as one.
