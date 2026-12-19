# Declarative model definitions

Status: implemented on `feat/model-definition`. Owning code:
`src/model/definition.rs`. CLI entry point: `ferrisres infer
--model-definition <path>`.

A model definition is a JSON file that describes a checkpoint in FerrisRes
terms: its dimensions, optional runtime features, and a regex map from the
checkpoint's tensor names to the canonical names the loader understands. It
lets you describe your own shapes or map an existing unsupported GGUF model
without code changes.

`--model-definition` is an alternative to `--config` (and `--config-path`) and
is mutually exclusive with both. It is GGUF-only; the `--config` presets keep
working unchanged when it is not given.

## Schema

Top level (`ModelDefinition`):

| field         | type                 | required | notes |
|---------------|----------------------|----------|-------|
| `format`      | string               | yes      | must be `ferrisres.model_definition.v1` |
| `arch`        | `standard` \| `block_attn_res` \| `hybrid` | no | defaults to `standard` |
| `dims`        | object               | yes      | see below |
| `features`    | object               | no       | every field defaults |
| `tensor_map`  | array of entries     | yes      | at least one entry |
| `tokenizer`   | object               | no       | `{ "path": ..., "template": ... }` |

`dims` (`DefinitionDims`, all required, all non-zero):

| field          | meaning |
|----------------|---------|
| `hidden`       | residual-stream width |
| `layers`       | number of transformer layers |
| `heads`        | query heads |
| `kv_heads`     | key/value heads (`heads` for MHA) |
| `head_dim`     | width per head |
| `intermediate` | feed-forward intermediate width |
| `vocab`        | vocabulary size |

`features` (`DefinitionFeatures`), all optional:

| field            | default    | meaning |
|------------------|------------|---------|
| `rope_theta`     | `10000.0`  | RoPE base frequency |
| `rms_eps`        | `1e-6`     | RMSNorm epsilon (recorded; the loader may own the value) |
| `tie_embeddings` | `false`    | LM head shares the embedding table (then `lm_head.weight` is not required) |
| `activation`     | `"silu"`   | `silu`/`swiglu` or `gelu`/`gelu_tanh`/`geglu` |
| `visits`         | `1`        | loop depth |
| `latent_dim`     | `0`        | latent attention width, 0 = off |
| `attention`      | `"gqa"`    | `mha`, `gqa`, `mqa` or `mla` (descriptive) |
| `moe`            | absent     | `{ "experts": N, "top_k": K, "shared_experts": S }` |

`tensor_map` entries (`TensorMapEntry`):

| field     | meaning |
|-----------|---------|
| `pattern` | regex matched against each checkpoint tensor name |
| `to`      | canonical target; capture groups expand as `$1`, `${name}` |

## Example

```json
{
  "format": "ferrisres.model_definition.v1",
  "arch": "standard",
  "dims": {
    "hidden": 64,
    "layers": 2,
    "heads": 4,
    "kv_heads": 2,
    "head_dim": 16,
    "intermediate": 128,
    "vocab": 128
  },
  "features": {
    "rope_theta": 10000.0,
    "activation": "silu",
    "attention": "gqa"
  },
  "tensor_map": [
    { "pattern": "^token_embd\\.weight$", "to": "embedding.weight" },
    { "pattern": "^output_norm\\.weight$", "to": "final_norm.weight" },
    { "pattern": "^output\\.weight$", "to": "lm_head.weight" },
    { "pattern": "^blk\\.(\\d+)\\.attn_norm\\.weight$", "to": "layers.$1.attn_norm.weight" },
    { "pattern": "^blk\\.(\\d+)\\.attn_q\\.weight$", "to": "layers.$1.q_proj.weight" },
    { "pattern": "^blk\\.(\\d+)\\.attn_k\\.weight$", "to": "layers.$1.k_proj.weight" },
    { "pattern": "^blk\\.(\\d+)\\.attn_v\\.weight$", "to": "layers.$1.v_proj.weight" },
    { "pattern": "^blk\\.(\\d+)\\.attn_output\\.weight$", "to": "layers.$1.out_proj.weight" },
    { "pattern": "^blk\\.(\\d+)\\.ffn_norm\\.weight$", "to": "layers.$1.ff_norm.weight" },
    { "pattern": "^blk\\.(\\d+)\\.ffn_gate\\.weight$", "to": "layers.$1.ff_gate.weight" },
    { "pattern": "^blk\\.(\\d+)\\.ffn_up\\.weight$", "to": "layers.$1.ff_up.weight" },
    { "pattern": "^blk\\.(\\d+)\\.ffn_down\\.weight$", "to": "layers.$1.ff_down.weight" }
  ]
}
```

## Mapping an unsupported model

1. Inspect the checkpoint's tensor names, for example with
   `python -c "import gguf; ..."` or `strings model.gguf | grep -E 'blk|token'`.
2. Read the real dimensions from the tensor shapes: GGUF stores them in GGML
   order, innermost first (`ne[0]` is the input width of a projection,
   `ne[1]` the output width). For `token_embd.weight`, `ne[0]` is `hidden` and
   `ne[1]` is `vocab`.
3. Write one `tensor_map` entry per tensor family. Anchor patterns with
   `^...$` and capture layer numbers with `(\d+)`, then refer to them as `$1`
   in `to`.
4. Map at least the canonical tensors the loader requires for every layer:
   `embedding.weight`, `final_norm.weight`, `lm_head.weight` (unless
   `tie_embeddings`), and per layer `attn_norm.weight`, `q_proj.weight`,
   `k_proj.weight`, `v_proj.weight`, `out_proj.weight`, `ff_norm.weight` and
   either `ff_gate.weight`/`ff_up.weight`/`ff_down.weight` or, with `moe`,
   `moe_router.weight`, `moe_expert_gate.weight`, `moe_expert_up.weight`,
   `moe_expert_down.weight`.
5. Run `ferrisres infer --model-path model.gguf --model-format gguf
   --model-definition definition.json --prompt ...`.

The definition's map is merged over the built-in GGUF name map; definition
entries win. When a definition is supplied, the memory-mapped quantised fast
path is skipped, because it addresses tensors by their built-in GGUF names and
cannot honour a custom map.

## Refusals

Loading or validating a definition fails (by name) when:

- `format` is not `ferrisres.model_definition.v1`;
- any dimension in `dims` is zero;
- `tensor_map` is empty, or a `pattern` is not a valid regex;
- `features.moe.experts` is zero while `moe` is set;
- `activation` is not one of the recognised values (at `to_model_config`);
- one source tensor matches more than one `tensor_map` entry;
- a canonical tensor required by `dims` is not produced by the map (the
  missing canonical name is reported);
- a tensor the map produces has a shape that disagrees with `dims` (for
  example an embedding whose `ne[1]` is not `vocab`); the source tensor name,
  its canonical name, the actual shape and the expected shape are reported.

Tensors whose layout the definition does not pin down (fused projections,
stacked experts, biases) are passed through unchecked.
