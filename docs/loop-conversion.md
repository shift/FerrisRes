# Loop conversion: importing a model into the native structure

`ferrisres convert` takes a model that already exists, maps it into the
FerrisRes-native CPU structure (`CpuBlockAttnResModel`), and writes a native
`FRTRAIN1` training checkpoint with a chosen **looped depth** (`visits`). The
looped model applies the same stored layer stack `visits` times, so a
pretrained model can be extended without retraining from scratch and without
duplicating any weights.

The output is the same checkpoint format `train` writes: `train --resume`
continues from it and `infer --model-path` runs it.

## What is converted

| source | loader |
|---|---|
| FerrisRes-native `.gguf` (`general.architecture = "ferrisres"`) | `export_gguf::load_gguf_model` |
| native `.safetensors` + sibling `BlockMoeResConfig` `.json` | `checkpoint::load_model` |
| HuggingFace `.safetensors` (needs `--config` or `--config-path`) | `model_mapper` + `mapped_model_to_block_attnres` |

The mapping keeps the stored layer stack, the Block AttnRes layout, every
norm, the layer scalars, the embedding table and the (tied or untied) LM head.
Projections are transposed from the inference layout `[out, in]` to the trainer
layout `[in, out]`; the ternary inference weights are written as their
dequantised f32 values.

The looped depth only changes `visits` in the checkpoint's config. The
parameter count is unchanged by `visits`: the weights are shared, never copied.

## Commands

```sh
# Native GGUF -> checkpoint, one visit (exact round trip).
ferrisres convert --input model.gguf --output model.frs --visits 1

# Native GGUF -> two visits (looped; fine-tune before expecting quality).
ferrisres convert --input model.gguf --output model-2v.frs --visits 2

# Exported safetensors (prefix.json + prefix.safetensors).
ferrisres convert --input model.safetensors --output model.frs --visits 1

# HuggingFace safetensors: the preset (or config.json) describes the source.
ferrisres convert --input model.safetensors --output model.frs \
    --visits 1 --config qwen2-5-0.5b
```

`--max-seq` records the context length in the checkpoint. It defaults to the
source GGUF's `ferrisres.context_length` when present, else 2048.

Run the result:

```sh
ferrisres infer --model-path model.frs --prompt "Hello" --max-tokens 32 \
    --temperature 0 --tokenizer tokenizer.json
```

Fine-tune the looped model (the convert command prints this exact line):

```sh
ferrisres train --resume model.frs --data corpus.txt --seq-len <max-seq> \
    --visits 2 --hidden-dim <h> --num-blocks 1 --block-size <layers> \
    --heads <heads> --kv-heads <kv> --head-dim <d> --intermediate <i> \
    --vocab <v>
```

`--seq-len` must equal the checkpoint's recorded `max_seq`: the trainer builds
`F32Config.max_seq` from `--seq-len` and refuses a resume whose CLI config
differs from the checkpoint's.

## Round-trip guarantee (`--visits 1`)

With one visit the converted checkpoint computes exactly the source model.
Two properties make this exact rather than approximate:

* every non-projection tensor (embedding, head, norms, AttnRes norm, layer
  scalars) is copied verbatim;
* a projection is stored as `scale * ternary`. On the way back the converter
  recognises that shape and reconstructs the exact ternary values and scale
  (`scale = max|w|`), so `ternary -> f32 -> ternary` is the identity. A
  genuinely f32 checkpoint (not ternary-shaped) falls back to the standard
  absmean quantiser.

Verified by the library tests (see `src/training/loop_conversion.rs`). The
exact commands and results on `feat/loop-conversion`:

```sh
cargo test --lib convert --quiet
# test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 2356 filtered out

cargo test --lib convert_round_trip_preserves_greedy_output --quiet
# test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2364 filtered out

cargo test --lib convert_gguf_round_trip_preserves_greedy_output --quiet
# test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2364 filtered out
```

The `convert_round_trip_preserves_greedy_output` test converts a tiny model to
`FRTRAIN1`, loads it back, and asserts the greedy tokens are identical.
`convert_gguf_round_trip_preserves_greedy_output` goes one step further:
checkpoint -> GGUF (`export_checkpoint_gguf`) -> `load_gguf_model` -> greedy
comparison, then converts the GGUF back to a checkpoint and compares again.
That covers the exact `ferrisres convert --input model.gguf` loader on a
synthetic native GGUF (the smallest fixture: 2 layers, hidden 8, 2 heads,
head_dim 4, vocab 32).

## Looped smoke (`--visits 2`)

`convert_looped_smoke_runs_two_visits` converts at `--visits 2`, reloads the
checkpoint and runs a forward pass: the logits are finite and the layer count is
unchanged. This proves the checkpoint is structurally looped; it does **not**
prove quality.

> A model that was not trained looped usually degrades at `visits > 1`.
> Fine-tune with `train --resume` before using more than one visit.

## Limitations

* **Quality needs fine-tuning.** Re-applying a stack trained once is not the
  same function it was trained for. `visits > 1` is a starting point for
  fine-tuning, not a free upgrade.
* **Compute grows linearly.** Each visit runs the full layer stack and, with
  per-visit KV (the only mode this conversion produces), writes its own KV
  rows. Decode cost and KV memory scale with `visits`.
* **Dense, full attention, per-visit only.** MoE, GELU FFNs, PLE, KV sharing,
  hybrid linear attention, final-logit softcapping, partial rotary factors,
  per-layer rope thetas and a norm epsilon other than `1e-6` are refused by
  name (`convert: <code>: ...`) rather than silently dropped.
* **Inference precision is inherited.** The inference structure stores
  projections as ternary weights, so the checkpoint carries that quantised
  precision, not the source's original f32 values.
* **Resume needs a matching config.** The trainer currently hardcodes
  `rope_theta = 10000` and `eps = 1e-6`, so a source with another rope theta
  converts and infers but cannot resume yet.
* **Block AttnRes boundaries block resume.** Converted checkpoints keep the
  source block layout. The f32 trainer's block+LoRA path has an open gradient
  defect and `train --resume` refuses block-boundary checkpoints; `infer` still
  runs them.
* **CPU inference only.** `infer` reads the checkpoint on the CPU path;
  non-full attention and MoE checkpoints are refused by name.
