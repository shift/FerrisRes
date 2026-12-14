# GGUF export

Status: **implemented on `feat/gguf-export`** (based on `integrate/kernels` @ `81e4e70`, includes `feat/train-export`).

## Behaviour (one)

`ferrisres export --checkpoint <FRTRAIN1> --output <prefix> --format gguf
--quant q8_0` writes a GGUF whose metadata matches the model config and whose
tensors round-trip; `infer --model-format gguf` loads it.

## Files

- `src/training/export_gguf.rs` (new) — reuse `src/model/gguf.rs` readers.
- `src/main.rs` — add `--format` and `--quant` to `export`.
- `tests/gguf_export.rs` (new).

## Test (name it)

`gguf_export_round_trips`: export, load, assert tensor names/shapes and f32
equality for `q8_0` within the documented tolerance; assert the config fields.

## Verify

```
VERIFY: cargo test -p ferrisres gguf_export
```

## Out of scope

Ternary export, a 32k tokenizer, serving. Do not change the FRTRAIN1 format.

## Rules

One quantisation (`q8_0`) before `q4_k_m`. Report the file size and the tolerance.
Push the branch; no merge.

## Implementation (feat/gguf-export)

`ferrisres export --checkpoint <FRTRAIN1> --output <prefix> --format gguf
[--quant f32|f16|q8_0] [--tokenizer <tokenizer.json|artefact-dir>]` writes one
GGUF v3 file at `<prefix>.gguf`. The default `--format safetensors` path is
unchanged.

### What is written

- **Metadata**: `general.architecture = "ferrisres"`, `general.name`,
  `general.alignment = 32`, `general.file_type` (`0` f32, `1` f16, `7` q8_0)
  and `general.quantization_version = 2` when quantised. Every config field is
  under `ferrisres.*`: `context_length`, `embedding_length`, `block_count`,
  `feed_forward_length`, `vocab_size`, `attention.head_count`,
  `attention.head_count_kv`, `attention.key_length`, `attention.value_length`,
  `attention.layer_norm_rms_epsilon`, `rope.dimension_count`,
  `rope.freq_base`, `partial_rotary_factor`, `use_gelu`, `visits`, `experts`,
  `tie_embeddings`, `num_blocks`, `layers_per_block`, `boundary_layers`
  (when non-empty), `layer_scalars` (f32 array), `training_precision` and
  `checkpoint_step`.
- **Tensors**: standard GGUF names matching `GgufFile::standard_name_map`:
  `token_embd.weight`, `output.weight` (omitted for a tied checkpoint),
  `output_norm.weight`, `blk.N.attn_{q,k,v,output,norm,q_norm,k_norm}.weight`,
  `blk.N.post_attention_norm.weight`, `blk.N.pre_ffw_norm.weight`,
  `blk.N.post_ffw_norm.weight`, `blk.N.ffn_{gate,up,down}.weight`, plus
  `ferrisres.attn_res_norm` and the synthetic identity
  `ferrisres.attn_res_proj`. Row-major shapes are stored with GGUF dimensions
  reversed; `output.weight` is stored standard `[vocab, hidden]` row-major
  (dimensions `[hidden, vocab]`) and transposed back by the native loader.
  `layer_scalar` is in metadata, not a tensor.
- **Real storage types**: `f32` is exact on every tensor. `f16` and `q8_0`
  quantise every 2D matrix (including embedding/head); 1D norms stay `f32`.
  `q8_0` uses the exact block layout the existing `gguf::dequantize_q8_0`
  reads: per block of 32, a little-endian `f16` scale followed by 32 signed
  `i8` values (`q = round(x / f16(amax / 127))`). No header-only/fake
  quantisation is written. For the tiny synthetic round-trip fixture the file
  is **27,392 bytes** (31 tensors: 17 `q8_0` + 14 `f32`) versus the lossless
  `f32` file.
- **Tokenizers**: when `--tokenizer` is supplied, its bytes are hashed and its
  vocabulary is checked against the checkpoint (`export: tokenizer_vocab_mismatch`
  on mismatch). GGUF records `tokenizer.ggml.model = "gpt2"`,
  `tokenizer.ferrisres.sha256`, `tokenizer.ferrisres.vocab_size`, and
  `tokenizer.ferrisres.name` / `.version` derived from an artefact directory
  (`frs-tokenizer-32k/0.1.0`).

### Round-trip tolerance and loading

- `f32`: exact tensor equality; GGUF-loaded logits match the safetensors-loaded
  model within `1e-5` (tiny fixture: exact order).
- `f16`: per element `|dequant - original| <= 0.001 * max(1, |original|)`.
- `q8_0`: per element in a block
  `|dequant - original| <= 0.01 * max(1, max_abs_in_block)`.
- Loading uses `src/model/gguf.rs` (`load_gguf`, `load_tensor`) via
  `training::export_gguf::load_gguf_model`. `infer --model-format gguf` detects
  `general.architecture = "ferrisres"` and routes to the native CPU model path.
  Because the native CPU loader ternary-quantises `CpuLinear` weights on load,
  `q8_0` storage error can flip a weight across a ternary threshold; the test
  therefore also bounds logits by `0.5 * max(1, max_abs_logit)`, while the
  weight tolerance above is the tight documented bound.

### Named refusals (not implemented)

- `export: quant_not_supported` — `q4_k_m`, any other quant spelling, and
  ternary quantisation. No GGUF ternary tensor type (`TQ1`/`TQ2`) is
  implemented.
- `export: ternary_not_supported` — an `FRTRAIN1` checkpoint trained with
  `--precision ternary` (no silent substitution of the f32 master).
- `export: looped_not_supported` — `visits > 1`.
- `export: moe_not_supported` — `experts > 1`.
- `export: format_not_supported` — anything other than `safetensors`/`gguf`.
- `export: eps_not_representable` and the existing mapping/shape errors remain
  shared with the safetensors export.
- Tied embeddings are supported and omit `output.weight`. Old `FRTRAIN1` v1/v2
  checkpoints and old JSON configs still load; v2 exports to GGUF in a test.

### Tests

`tests/gguf_export.rs`: **7 passed, 0 failed** (`cargo test --test gguf_export`):
`gguf_export_round_trips` (the named task test), f32/f16 lossless/tolerance,
tied-head omission and load, named refusals, tokenizer metadata + mismatch,
old v2 checkpoint export, and CLI export + `infer --model-format gguf` + named
CLI refusal for `q4_k_m`. Existing `tests/export_round_trip.rs`: **5 passed,
0 failed**. `cargo check --all-targets` passes with only pre-existing warnings.
