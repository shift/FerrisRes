# Evaluation and tokenizer foundation

Status: **implemented and tested on synthetic fixtures; no real model
perplexity yet.** Base: `integrate/kernels` @ `1ba162d` (MoE packed/skip/EDA,
CCA mixer, real distill gradients merged).

This branch adds the evaluation/tokenizer foundation every architecture
ablation needs. It does not touch attention/MoE/CCA kernel math or training
gradients, and it never downloads a model or calls an external service.

## What exists now (and what was already there)

- **Tokenizer trainer already existed** on this branch:
  `src/tokenizer/train.rs`, `ferrisres tokenizer train/inspect/fertility`, and
  the experimental committed artefact
  `artifacts/frs-tokenizer-32k/0.1.0/` (`tokenizer.json` SHA-256
  `98aa17a1e7d02e033647dd171d26a73872a2ae49b341bb39d1ce5387963feaf8`, vocab
  32,768, 5,684-file sample manifest). It is deterministic and offline. It was
  kept, not duplicated. It was trained on a small 5,684-file (~24 MB)
  licence-clean sample, not the full weighted production mix; treat it as an
  experimental build proof.
- **Held-out evaluation extends the existing `evaluate` command**
  (`src/main.rs`). The old inline Gemma byte-level `--model-path ... --config
  e2b --text ...` path is retained as the legacy mode; the command now also
  accepts native Block-Moe-Res checkpoints with `--checkpoint/--model`,
  `--tokenizer`, and a `--data` text/JSONL/token-shard file. There was no
  earlier file-based held-out runner to duplicate.
- **Tokenizer validation is new** (`src/tokenizer/validate.rs`,
  `ferrisres tokenizer validate`). It is fail-closed and named-error based.
- **Held-out harness is new** (`src/eval/mod.rs`,
  `ferrisres evaluate --checkpoint ... --tokenizer ... --data ...`).
- **Checkpoint config metadata**: `BlockMoeResConfig` (and
  `BlockAttnResConfig::vocab_size`) now carry optional `tokenizer`,
  `tokenizer_version`, `tokenizer_sha256`, `special_tokens` fields with serde
  defaults, so old configs still load. Export leaves them `None`; a trainer that
  knows its tokenizer records them in the config JSON.

## Commands

Validate a tokenizer against a config or a checkpoint (prefix, `.json`,
`.safetensors`, or an `FRTRAIN1` training checkpoint):

```bash
ferrisres tokenizer validate \
  --tokenizer artifacts/frs-tokenizer-32k/0.1.0/tokenizer.json \
  --checkpoint <checkpoint-prefix>
# or --config <config.json>, optional --sample <utf8-file>, --json
```

Checks: vocabulary size against config and `embed_tokens` rows; recorded
`tokenizer_sha256`; canonical special-token ids and optional config special
ids; encode/decode round trips over deterministic sample text (all ASCII,
Latin-1/UTF-8, tabs, indentation, trailing spaces, optional sample); no
out-of-vocabulary or `<unk>` ids. Every refusal is a named error such as
`tokenizer_vocab_mismatch`, `tokenizer_checkpoint_vocab_mismatch`,
`tokenizer_sha256_mismatch`, `tokenizer_special_missing`,
`tokenizer_special_id_mismatch`, `tokenizer_roundtrip_mismatch`,
`tokenizer_unknown_token`.

Held-out evaluation:

```bash
ferrisres evaluate \
  --checkpoint <native-prefix|.safetensors> \
  --tokenizer <tokenizer.json> \
  --data <held-out.txt|held-out.jsonl|tokens.bin> \
  --data-format auto --chat-template gemma \
  --seq-len 128 [--stride N] [--device cpu|gpu] [--json]
```

- Tokenisation matches training (`TrainingExample::render` + `\n` per example);
  `--data-format tokens` reads little-endian `u16` shards and checks ids
  against the tokenizer vocabulary.
- Deterministic chunking: windows of at most `seq_len` input tokens; default
  stride is `seq_len - 1`, so every target token after position 0 is scored
  exactly once with its preceding context. Larger strides skip targets and
  `tokens_scored` reports the exact count used.
- Refuses empty files, files shorter than `seq_len + 1` tokens, unknown/out of
  vocabulary tokens, non-finite logits/loss and any tokenizer/config/checkpoint
  mismatch with named errors (`eval_corpus_empty`, `eval_corpus_too_short`,
  `eval_unknown_token`, `eval_tokenizer_*`, `tokenizer_*`).
- Reports `tokens_total`, `tokens_scored`, `chunks`, `mean_nll`, `perplexity`,
  `elapsed_ms`, `tokens/sec`, device, seq_len/stride, tokenizer SHA, and the
  ablation flags both as configured and effective:
  `use_packed_moe_experts`, `moe_skip_expert`, `moe_skip_bias`,
  `use_eda_router`, `eda_router_hidden`, `eda_router_state_dim`,
  `router_states_scale`, `visits`, `kv_sharing`.
- Checkpoint loading goes through `checkpoint::load_model`, so checkpoints with
  the merged opt-in flags load and run with those flags. EDA router carried
  state is reset before each chunk (state only, not math) so chunk order cannot
  change a chunk's score.
- CPU forward is the default and fully supported. `--device gpu` uses
  `CpuBlockAttnResModel::forward_gpu` only when no opt-in MoE flag is active;
  with any active flag it refuses by name (`eval_device_unsupported`) instead
  of silently ignoring the flag.
- `--json` writes the record to stdout; diagnostics go to stderr.

## Tests and exact commands

```bash
CARGO_TARGET_DIR=/home/shift/code/ferris-target-eval \
  nix develop --command cargo check --all-targets
# result: Finished dev (warnings are pre-existing unrelated warnings)

CARGO_TARGET_DIR=/home/shift/code/ferris-target-eval \
  nix develop --command cargo test --test eval_foundation
# result: 5 passed; 0 failed

CARGO_TARGET_DIR=/home/shift/code/ferris-target-eval \
  nix develop --command cargo test --test tokenizer_32k
# result: 7 passed; 0 failed
```

`tests/eval_foundation.rs` covers:

1. `synthetic_heldout_eval_is_deterministic_and_counts_tokens` — tiny synthetic
   MoE checkpoint + trained fixture tokenizer + toy text/JSONL corpus; checks
   exact `tokens_total`, `tokens_scored == tokens_total - 1`, deterministic
   `mean_nll` across two runs, text/JSONL parity, and named failure on empty and
   too-short corpora.
2. `tokenizer_validate_round_trips_and_names_mismatches` — valid report,
   vocab/sha/special-id mismatches by name, different tokenizer refused against
   checkpoint, eval refuses sha mismatch before scoring.
3. `eval_reports_active_opt_in_moe_flags` — toggles
   `use_packed_moe_experts`, `moe_skip_expert`, `use_eda_router` in the tiny
   checkpoint config, verifies the loader reports them configured/effective and
   lists them in `active_flags`, and verifies the config still deserializes as
   `BlockMoeResConfig`.
4. `cli_tokenizer_validate_and_eval_succeed_and_refuse_by_name` — end-to-end
   CLI for `tokenizer validate`, `evaluate --json`, and named refusal of a
   mismatched config.
5. `committed_32k_tokenizer_validates_against_32k_config` — validates the
   committed 32,768-token artefact's hash, vocab, special ids and round trips.

## Real vs synthetic

| item | status |
|---|---|
| BPE trainer, inspect, fertility, committed 32k artefact | real, deterministic, offline; committed artefact trained on small experimental sample |
| Tokenizer validation | real, fail-closed, tested on both synthetic and committed 32k artefact |
| Native checkpoint held-out eval | real API/CLI over the existing CPU forward; tested on tiny synthetic checkpoints only |
| Synthetic test model/tokenizer/corpus | synthetic-only fixtures in `tests/eval_foundation.rs` |
| Real model perplexity / real ablation scores | **not run**: no real weights exist on this branch |
| GPU held-out path | wired to existing `forward_gpu`, refuses active MoE ablation flags by name; not run here (no GPU test in this branch) |
| Production 32k corpus mix / trained tokenizer | still open; committed 32k is the small experimental sample |

## Remaining gaps

- No real trained checkpoint exists, so no real perplexity/per-language
  perplexity/quantisation-gap numbers have been produced yet.
- The committed 32k tokenizer is built from a ~24 MB sample, not the weighted
  corpus mix in `docs/tokenizer.md`; fertility against the teacher is unmeasured.
- `export --format gguf --tokenizer <tokenizer.json|dir>` records tokenizer
  name/version/sha256 metadata in the GGUF (and refuses a vocab mismatch); the
  safetensors config path still leaves tokenizer fields `None` (a config must
  carry them, or validation checks vocab/special/round-trip only).
- The GPU forward has no packed/skip/EDA ablation path; the harness refuses
  rather than silently scoring a different architecture.
- The broader eval-runner suites (`--suite ...` records, conformance, long
  context, safety) remain separate future work in `docs/eval-runner.md`.
