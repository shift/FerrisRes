# Refactor: neutral names for the generic transformer machinery

Status: implemented on `refactor/model-naming`, rebased onto `main` after the
serving-seam, tool-prefix-cache and multi-GPU merges. It also renames
`src/inference/gemma_prefix_cache.rs` → `model_prefix_cache.rs` and
`GemmaPrefixSession` → `ModelPrefixSession`, `GemmaPromptPrefill` →
`PromptPrefill`.

The mismatch this fixes is simple: `src/model/gemma_mapper.rs` and the
`Gemma4*` types around it had become the generic HuggingFace/GGUF transformer
loader and forward pass. They load Gemma presets, but also LLaMA, Mistral,
Mixtral, Phi-3, Qwen2 and MiniCPM5. Calling the shared machinery "Gemma 4"
made every new architecture look like a special case and made the public API
actively misleading.

Only the Gemma-specific presets, tensor-name conventions and architecture
documentation keep Gemma names. The generic machinery is now named for what it
does.

## Final rename map

| Old | New | Notes |
| --- | --- | --- |
| `src/model/gemma_mapper.rs` | `src/model/model_mapper.rs` | file moved with `git mv` |
| module `gemma_mapper` | module `model_mapper` | all `use` paths and docs updated |
| `Gemma4Config` | `ModelConfig` | no existing `ModelConfig` in the crate |
| `Gemma4Teacher` | `ModelTeacher` | |
| `MappedGemma4Model` | `MappedModel` | the proposed `Gemma4Model` spelling did not exist; this was the actual model container |
| `Gemma4FfnWeights` | `FfnWeights` | |
| `Gemma4AttnWeights` | `AttnWeights` | |
| `Gemma4LayerWeights` | `LayerWeights` | |
| `Gemma4WeightMapper` | `WeightMapper` | |
| `Gemma4Student` | `DistilledStudent` | |
| `Gemma4KvCache` | `DenseKvCache` | deliberately **not** `ModelKVCache`, which already exists in `crate::inference` |
| `Gemma4ForwardResult` | `ForwardResult` | |
| `load_gemma4_model` | `load_model` | safetensors entry point; not in the original proposal but part of the same public API |
| `load_gemma4_model_mmap` | `load_mmap_model` | |
| `load_gemma4_model_gguf` | `load_gguf_model` | |
| `load_gemma4_model_gguf_quant` | `load_gguf_model_quant` | private helper |
| `gemma4_to_block_attnres` | `mapped_model_to_block_attnres` | conversion is architecture-neutral |
| test `rope_matches_cpu_gemma_mapper` | `rope_matches_cpu_model_mapper` | tests the shared RoPE helper |
| test `test_gemma4_to_block_attnres_config` | `test_mapped_model_to_block_attnres_config` | tests the shared conversion helper |

No collisions were found for the proposed names. `ModelKVCache` was the only
near-collision, so the simple dense mapper cache is named `DenseKvCache` to be
unambiguously distinct from `inference::ModelKVCache`.

## Names intentionally kept

These are genuinely Gemma-specific or describe Gemma architecture, so they were
not renamed:

- Presets on `ModelConfig`: `gemma4_e2b`, `gemma4_e4b`, `gemma4_12b`,
  `gemma4_27b`, `gemma4_27b_mm`, `gemma4_26b_a4b`, `gemma4_31b`.
- `DistillationConfig::for_gemma4_e2b`, `for_gemma4_e4b`, `for_gemma4_12b`.
- Tensor maps: `Gemma4TensorNames`, `Gemma4MmTensorNames`.
- Architecture detection: `DetectedArchitecture::Gemma4` and `Gemma4Mm`, plus
  the GGUF `"gemma"` architecture string.
- Tokenizer/chat formatting: `ChatTemplate::Gemma`, `render_gemma`, and the
  `gemma` CLI template name.
- Gemma 4 feature documentation in `src/model/block_attn_res.rs`,
  `src/model/cpu_block_attn_res.rs`, `src/model/model_mapper.rs` (sandwich
  norms, PLE, shared KV, per-head Q/K/V norm, softcapping) and the architecture
  notes under `docs/architecture/`.
- Gemma preset tests such as `test_gemma4_e2b_config` and
  `test_distillation_config_gemma4`.
- GGUF metadata comments for Gemma extras / PLE, and the multimodal naming
  diagnostic for `model.language_model.*`.
- Local test variables named `gemma_cfg` where the value really is a Gemma
  preset compared against a LLaMA preset.

## Backwards compatibility

No aliases were added. The crate is pre-1.0 (`0.2.12`) and these names are not an
external contract; keeping aliases would preserve exactly the misleading
vocabulary this refactor removes. Internal callers, docs, benches and tests were
all updated in the same change.

## Verification

Run in the Nix dev shell:

```sh
nix develop --command cargo check --all-targets
nix develop --command cargo test -p ferrisres --lib
nix develop --command cargo fmt --all -- --check
```

The real MiniCPM5 GGUF smoke test was run with the old ignored test, now using
the renamed loader:

```sh
FERRISRES_MINICPM_GGUF=/tmp/minicpm5_full.gguf \
FERRISRES_MINICPM_TOKENIZER=/tmp/tok_openbmb_MiniCPM5-1B.json \
nix develop --command cargo test -p ferrisres --lib minicpm5_greedy -- --ignored --nocapture
```

## Rebase script for in-flight branches

After rebasing a branch onto the new `main`, run this from the repository root.
It is idempotent: files that already use the new names simply do not match.

```bash
#!/usr/bin/env bash
set -euo pipefail

# 1. Move the module. Skip if a rebase already applied the rename.
if [ -f src/model/gemma_mapper.rs ]; then
  git mv src/model/gemma_mapper.rs src/model/model_mapper.rs
fi

# 2. Rewrite every old public identifier, longest prefixes first.
mapfile -t files < <(
  git grep -l -E \
    'Gemma4(Config|Teacher|FfnWeights|AttnWeights|LayerWeights|WeightMapper|Student|KvCache|ForwardResult)|MappedGemma4Model|gemma_mapper|load_gemma4_model|gemma4_to_block_attnres' \
    -- src tests benches examples docs README.md ROADMAP.md 2>/dev/null \
  | grep -v '^docs/refactor-model-naming\.md$' || true
)

if [ "${#files[@]}" -gt 0 ]; then
  perl -pi -e '
    s/\bMappedGemma4Model\b/MappedModel/g;
    s/\bGemma4Teacher\b/ModelTeacher/g;
    s/\bGemma4Config\b/ModelConfig/g;
    s/\bGemma4FfnWeights\b/FfnWeights/g;
    s/\bGemma4AttnWeights\b/AttnWeights/g;
    s/\bGemma4LayerWeights\b/LayerWeights/g;
    s/\bGemma4WeightMapper\b/WeightMapper/g;
    s/\bGemma4Student\b/DistilledStudent/g;
    s/\bGemma4KvCache\b/DenseKvCache/g;
    s/\bGemma4ForwardResult\b/ForwardResult/g;
    s/\bload_gemma4_model_gguf_quant\b/load_gguf_model_quant/g;
    s/\bload_gemma4_model_gguf\b/load_gguf_model/g;
    s/\bload_gemma4_model_mmap\b/load_mmap_model/g;
    s/\bload_gemma4_model\b/load_model/g;
    s/\bgemma4_to_block_attnres\b/mapped_model_to_block_attnres/g;
    s/\bgemma_mapper\b/model_mapper/g;
  ' "${files[@]}"
fi

# 3. Let rustfmt reflow signatures and module declarations.
nix develop --command cargo fmt --all

# 4. Prove no old generic symbol is left, then compile.
git grep -n -E \
  'Gemma4(Config|Teacher|FfnWeights|AttnWeights|LayerWeights|WeightMapper|Student|KvCache|ForwardResult)|MappedGemma4Model|gemma_mapper|load_gemma4_model|gemma4_to_block_attnres' \
  -- src tests benches examples docs README.md ROADMAP.md || true
nix develop --command cargo check --all-targets
```

Do **not** run the substitution against this document: it documents the old
names on purpose, so the `grep -v` above excludes `docs/refactor-model-naming.md`
from the rewrite.

## Conflict surface

All five in-flight branches modify at least these paths, which this branch also
changed:

- `src/model/gemma_mapper.rs` → `src/model/model_mapper.rs` (delete/modify
  conflict; resolve by taking the branch's content at the old path, then run the
  script)
- `src/main.rs`
- `src/model/mod.rs`
- `src/model/quant_gemv.rs`
- `src/inference/cpu_generator.rs`

Per branch:

| Branch | Extra old-name / conflict surface | Action when rebasing |
| --- | --- | --- |
| `feat/openai-server` | shared paths only | run the script, then `cargo check --all-targets` |
| `feat/prefix-cache` | new `src/inference/gemma_prefix_cache.rs`; `src/inference/mod.rs`; `GemmaPrefixSession`; comments/references to `Gemma4KvCache` / `Gemma4Teacher`; `model_mapper::test_support::tiny_llama_teacher` | rename the module to `model_prefix_cache` (or fold into `prefix_kv_cache`), `GemmaPrefixSession` → `ModelPrefixSession`, and rewrite references to `DenseKvCache` / `ModelTeacher` |
| `feat/trial-eval` | `src/inference/trial.rs` implements `TrialModel` for `model::gemma_mapper::MappedGemma4Model` and calls `Gemma4Teacher`; `docs/weight-trial.md` references `src/model/gemma_mapper.rs` and an old test path | run the script; update the `TrialModel` impl to `model_mapper::MappedModel` / `ModelTeacher`; fix the doc paths |
| `feat/multi-gpu-train` | shared paths only | run the script, then check feature combinations |
| `feat/qwen4-arch` | `docs/research/qwen4exp-port.md` references `src/model/gemma_mapper.rs` | run the script; update the table row to `src/model/model_mapper.rs` |

The shared conflict is expected: those branches were cut before the rename and
carry their own edits to the mapper, CLI and call sites. Resolving by applying
the mapping script to the branch's versions of the files is safer than taking
either side of the rename conflict wholesale.
