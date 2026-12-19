# CLI surface

Status: **register, 2026-11-26.** What the `ferrisres` binary offers on the
development branches. It is **not** a release description: a command is only
released when it is in a tagged `.deb`. The Rust API reference is separate
(`api-reference.md`).

## Global

| command | state | notes |
|---|---|---|
| `ferrisres --version` | release (since `51b750a`; clap was missing the attribute) | prints the crate version |
| `ferrisres info` | release | device/module summary |
| `ferrisres devices [--json]` | `feat/gpu-selection` | adapters, index, limits, software flag |
| `ferrisres grammars list/fetch` | release | tree-sitter wasm registry |

## Training

| command | state | notes |
|---|---|---|
| `ferrisres train` | `feat/train-cli` | f32 reference loop; real backward + Adam |
| `--data`, `--data-format`, `--chat-template` | `feat/train-cli` | text/JSONL, shared renderer |
| `--hidden-dim`, `--num-blocks`, `--block-size`, `--epochs`, `--batch-size`, `--learning-rate` | `feat/train-cli` | plain block config only |
| `--seq-len` (128), `--vocab` (259), `--seed` (42) | `feat/train-cli` | byte tokenizer until the 32k one lands |
| `--checkpoint-every`, `--output`, `--resume`, `--log-every` | `feat/train-cli` | `FRTRAIN1` checkpoints |
| `--lora-rank` | `feat/train-cli` | **rejected**: the block+LoRA path is the open defect |
| `--device <cpu\|gpu>` | in 0.2.5 (`int/gpu-deb` `21aed9c`) | default CPU; GPU picks the adapter via `WGPU_ADAPTER_INDEX` |
| `--rank`, `--world-size`, `--exchange-dir`, `--exchange-every` | `int/train-multi-gpu` | window sharding, init identity, exchange, resume refusal; CPU path only |
| `ferrisres eval-native --checkpoint … --data … --seq-len …` | `feat/native-eval` | held-out CE/perplexity on the exact training forward; `native-eval.md` |

## Distillation

| command | state | notes |
|---|---|---|
| `ferrisres distill` | release (blocked path) | teacher forward + CPU student; the blocked config refuses |
| `--model-path`, `--model-format`, `--config`, `--tokenizer` | release | teacher load |
| `--seq-len`, `--steps`, `--learning-rate`, `--temperature` | release | |
| `--data`, `--data-format`, `--chat-template`, `--require-provenance` | release | |
| `--output`, `--checkpoint-every`, `--resume`, `--log-every` | release | |
| `--converge`, `--converge-patience` | release | stop on a plateau |
| `ferrisres synthetic generate` | `feat/hosted-synthetic-generator` | OpenAI-compatible hosted SFT/tool-trace text only (no hidden states/KD logits); provider URL/key/model from env or gitignored config |
| `ferrisres synthetic validate` | `feat/hosted-synthetic-generator` | dataset-format/provenance/tokenizer counts and rejections |

## Benchmarks

| command | state | notes |
|---|---|---|
| `ferrisres benchmark` | release | kernel benchmark |
| `ferrisres benchmark teacher` | `feat/teacher-benchmark` | `metric=teacher_prefill_tps`, JSON record |
| `--model-path`, `--model-format`, `--config`, `--tokenizer` | `feat/teacher-benchmark` | |
| `--seq-len`, `--iterations`, `--warmup`, `--json` | `feat/teacher-benchmark` | |

## Multi-process

| command | state | notes |
|---|---|---|
| `ferrisres workers --world-size N -- <cmd>` | `feat/multi-gpu` | enumerates, refuses if adapters < N, spawns one child per adapter |
| `--cpu` | `int/train-multi-gpu` | skips adapter enumeration; one CPU slot per rank |
| evidence `rank-*.json`, `launch.json` | `feat/multi-gpu` | adapter, rank, elapsed, tokens/s if written |

## Inference

| command | state | notes |
|---|---|---|
| `ferrisres infer` | release | prompt → tokens; teacher-mapped skeleton without a model path |
| `--model-path`, `--model-format`, `--tokenizer`, `--config` | release | |
| `--prompt`, `--max-tokens`, `--temperature`, `--template` | release | |
| `--stop-sequences` | release | comma-separated or repeated; defaults to `<done>` (`infer` and `serve`) |
| `--yarn-scale`, `--armor`, `--cognitive` | release | |
| `--persist-kv`, `--kv-path` | release | Hull-KV persistence (skeleton path) |
| `--prefix-cache <dir>`, `--cache-budget-bytes <n>` | `feat/prefix-cache-wiring` | opt-in prefix KV cache (default off; budget default 64 MiB); native-checkpoint and student paths, keyed by model/config + tokenizer + principal |
| `ferrisres convert --input <gguf\|safetensors> --output <checkpoint.frs> --visits <n>` | `feat/loop-conversion` | imports a model into the native structure and writes an `FRTRAIN1` checkpoint with looped depth; `train --resume` and `infer --model-path` read it; see `loop-conversion.md` |

## Planned, not present

| command | owner |
|---|---|
| `ferrisres export --checkpoint … --output … [--format safetensors\|gguf] [--quant f32\|f16\|q8_0] [--tokenizer <path>]` | in 0.2.4 (`int/kaggle-deb` `efdde0b`) + `feat/gguf-export` | safetensors writes `.safetensors` + `.json`; gguf writes `<output>.gguf` with config/tokenizer metadata; `infer --model-format safetensors\|gguf` loads the native artefact; `q4_k_m`, ternary, looped and MoE GGUF export are named refusals |
| `ferrisres infer --activation-report <path>` | `weights-usage.md` |
| `ferrisres edit verify/apply --base … --manifest … --out …` | `weights-usage.md` |
| `ferrisres corpus build/verify/stats/sample` | `corpus-builder.md` |
| `ferrisres eval --suite …` | `eval-runner.md` |
| `ferrisres eval-results --dataset-id … --task-id … --value …` | `eval-results.md` |
| `ferrisres evaluate --checkpoint … --tokenizer … --data …` | eval foundation | held-out native loss/perplexity; validates tokenizer, reports ablation flags |
| `ferrisres tokenizer train/inspect/fertility/validate` | tokenizer | deterministic BPE trainer + fail-closed validation |
| `ferrisres identity` | `model-identity.md` |
| `ferrisres embed --head …` | `embedding-head.md` |

## Rules

1. A command is "release" only when a tagged `.deb` contains it; a branch is not
   a release.
2. Model commands need **no licence key**; a licence belongs to the harness, not
   the model.
3. `--help` is the contract; this register is the map. If they disagree, `--help`
   is right.
4. Every command that writes prints a path, and every command that can refuse
   names the reason and the field.
