# Native evaluation (`ferrisres eval-native`)

Status: **implemented, 2026-12-11.** `ferrisres eval-native` computes held-out
cross-entropy and perplexity for an `FRTRAIN1` checkpoint on the **exact
training forward**. `ferrisres evaluate` scores a Gemma preset from text, and
`ferrisres eval-results` records a score; neither could evaluate a checkpoint
this repository trains.

## What it does

1. Loads the checkpoint with `train_loop::load_checkpoint`.
2. Takes the architecture from the checkpoint’s stored `F32Config` — not from
   CLI flags. RiRoPE reindexing, the MTP module, looped visits and routed MoE
   are rebuilt exactly as training stored them.
3. Refuses a sharded checkpoint (`world_size > 1`), a precision other than the
   stored one, a `--seq-len` beyond the stored `max_seq`, a non-plain block
   config, and an attention pattern the GPU graph cannot run.
4. Reads the first `--windows` fixed windows of the packed token shard, in token
   order from the shard start. Nothing is sampled, so two runs on one checkpoint
   and shard score the same examples.
5. Runs `GpuModel::forward` per window and reads the loss scalar. No backward
   pass runs and activations are dropped immediately.
6. Reports mean cross-entropy (CE), perplexity `exp(CE)`, per-window min/max CE,
   windows and tokens scored, checkpoint step, precision, MTP weight, RiRoPE
   spec, model config and adapter name.

The window loop is shared with training validation
(`gpu_train_loop::validation_window_losses`), so evaluation cannot drift into a
second forward implementation.

## CLI

```bash
ferrisres eval-native --checkpoint <ckpt> --data <val-shard.bin> \
  --data-format tokens --seq-len 4096 --windows 64 --device gpu \
  [--precision f32] [--json <out.json>] [--eval-results <dir>]
```

- `--checkpoint` — `FRTRAIN1` checkpoint written by `train`.
- `--data` — packed little-endian `u16` token shard, the same format
  `--data-format tokens` reads for training.
- `--seq-len` — window length; must not exceed the checkpoint’s stored
  `max_seq`.
- `--windows` — maximum windows to score, deterministic from the shard start
  (default 64). A shorter shard scores fewer windows.
- `--device` — `gpu` only; the native training forward is the GPU graph.
- `--precision` — optional assertion. Omitted, the checkpoint’s stored
  precision is used. A mismatch is refused.
- `--ternary-group-size` — needed only for a ternary checkpoint; the group size
  is not stored in the header, and the trainer default is 64.
- `--json` — writes a machine-readable summary.
- `--eval-results` — optional output directory for the existing
  `eval_results::write_entry` writer. It writes one `cross_entropy` entry under
  `<dir>/.eval_results/`; the Hub schema has one metric value per entry, so
  perplexity and the run details are recorded in `notes`.

## Output shape

```
native eval: checkpoint=/path/tiny.bin step=16
precision=f32 adapter="Intel(R) HD Graphics 530 (SKL GT2) (Vulkan)"
model: hidden=16 layers=2 heads=2 kv_heads=2 head_dim=8 intermediate=32 vocab=32 max_seq=8 visits=1 experts=1 tied=false attention=full_attention
features: mtp_loss_weight=none rirope=none
data: path=/path/tokens.bin seq_len=8 windows=4 tokens=32
cross_entropy: mean=2.869100 min=2.728294 max=3.078706 perplexity=17.621149
windows_ce: [3.078706, 2.843575, 2.825824, 2.728294]
```

The JSON summary carries the same numbers plus every per-window CE and the full
model config.

## Refusals

| input | result |
|---|---|
| checkpoint precision ≠ `--precision` | `precision mismatch`, naming both precisions |
| `--seq-len` > stored `max_seq` | shape error, naming both values |
| checkpoint `world_size > 1` | shape error, naming the recorded world size |
| MTP module at `bf16`/`ternary` | unsupported, naming MTP and the precision |
| non-plain block config, non-full attention | unsupported |
| data format other than `tokens` | unsupported |
| shard shorter than one window | shape error, naming the window length |
| `--device` other than `gpu` | unsupported |

## Tests

`cargo test --lib training::native_eval::` runs eight tests on the adapter the
machine exposes; `FERRISRES_ALLOW_SOFTWARE=1` lets CI use llvmpipe. The two
scoring tests skip with a printed reason only when no adapter can be created.

- finite CE on a tiny random-weight checkpoint, CE near `ln(vocab)` within a
  wide tolerance, min/max bracketing the mean;
- bit-identical CE and per-window values across two runs;
- precision, seq-len, world-size, MTP-precision, missing-MTP/RiRoPE and
  short-shard refusals.

## Not verified here

- A full-size production checkpoint (hidden 4096-class shapes) was not scored;
  the tests and the smoke run use a tiny model.
- Only the f32/GPU path was executed. `bf16` and `ternary` checkpoints build the
  same way but were not measured.
- Ternary group size is not in the checkpoint header; a ternary evaluation
  relies on the caller passing the value training used.
- The MTP auxiliary loss is not reported; the reported CE is the main next-token
  loss, exactly the number training logs as `loss`.
