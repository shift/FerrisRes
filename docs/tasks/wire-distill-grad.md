# Wire the real distillation gradient into the CLI

Status: **done.** The CLI `ferrisres distill` path now uses the reverse-mode
gradient in `src/training/block_backward.rs`; the old `compute_lora_grad` proxy
in `src/main.rs` is deleted.

## What is real now

`CpuBlockAttnResModel::compute_distill_gradients` propagates gradients from
`d_logits` through the same forward body `forward_train` records:

- final-norm Jacobian and tied / untied LM head;
- per-layer `d_hidden` and the attention softmax/value/projection Jacobian;
- causal inter-block attention including the block-summary suffix-sum gradient;
- dense FFN (gate/up/down, GELU or SiLU);
- MoE FFN with top-k routing, expert gate/up/down LoRA gradients, per-expert
  effective weights (including the LoRA delta), and router-weight gradients
  (`renormalize_topk` both on and off);
- PLE injection, including the gradient through the PLE gate back into the
  residual stream (and therefore earlier layers);
- KV-sharing layers (`num_kv_shared_layers`): shared-layer K/V gradients are
  accumulated back into the source layer's K/V projections; shared layers do
  not receive dead K/V adapter gradients because their forward does not run
  those projections;
- optional hidden-state MSE layer-output gradients and the MoE load-balance
  auxiliary-loss gradient (`BackwardExtras`).

The CLI passes the KL gradient from `kl_divergence_loss_and_grad`,
hidden-state MSE gradients (when compared), and the 0.01 load-balance weight to
`compute_distill_gradients`, then applies the result through
`apply_model_gradients` with the profile optimizer.

`forward_train` now matches the inference forward ordering: PLE is injected
after the FFN residual and `layer_scalar` is applied once to the whole layer
output. Extra activation storage is limited to the raw pre-`post_ffn_norm` FFN
output `[seq, hidden]` and each expert's pre-activation gate `[intermediate]`;
attention probabilities are replayed instead of stored.

## Still refused (named errors, never `None`)

`DistillGradError` names every refusal:

- `UnsupportedPath("loop_visits ...")` — `forward_train` applies the stored
  layer stack once, so looped `visits > 1` is refused.
- `UnsupportedPath("loop_kv_sharing ...")` — loop-level `KvSharing` /
  `local_window` (the looped-model KV mode) is refused; Gemma-style
  `num_kv_shared_layers` is supported as above.
- `UnsupportedLoraModule { layer_idx, module }` — adapters on modules the
  training forward does not consume (for example `ple_gate`, or dense FFN
  modules) are refused by name instead of receiving a zero/surrogate gradient.
- `MissingActivations` / `Shape` — malformed activation tensors or configs.

## CLI fail-closed checks

- `distill_tokenizer_mismatch`: a provided tokenizer whose vocabulary differs
  from the model config or loaded embedding vocabulary is refused before any
  teacher precompute. Teacher and student are both built from the same mapped
  weights, so a mismatched tokenizer cannot train them against different token
  spaces.
- `distill_config_unsupported`: `student.validate_distill_gradient()` runs
  before the training loop and refuses unsupported configs with the named error
  above.

## Tests

`tests/distill_lora_grad.rs`:

- `distill_lora_grad_matches_the_audit` — dense blocked fixture finite
  difference against the real CLI gradient path (measured max relative error
  ~2.3e-4 on `q_proj`, ~4.6e-4 on layer-1 `o_proj`).
- `moe_expert_lora_gradient_matches_finite_difference` — MoE expert gate/down
  LoRA plus router weight finite difference (measured ~5e-4).
- `ple_and_kv_sharing_gradients_match_forward_and_finite_difference` — PLE +
  KV-sharing forward parity and layer-0 V-gradient finite difference through a
  shared layer (~1.6e-4).
- `tiny_distill_step_reduces_loss_on_fixed_batch` — one MoE KL distill step
  through `compute_distill_gradients` + `apply_model_gradients` lowers fixed
  batch loss.
- `unsupported_paths_return_named_errors_not_none` — `ple_gate` adapter and
  looped visits return named errors.
- `old_checkpoint_configs_still_load` — old config JSON missing newer optional
  fields parses, and a checkpoint with those fields stripped reloads.

Verify:

```
VERIFY: cargo test -p ferrisres distill_lora_grad
VERIFY: cargo test -p ferrisres --test distill_lora_grad
```

## Remaining bottleneck

The gradient path is no longer the training blocker. The remaining gap to a
useful distill run is tokenizer/evaluation coverage at scale: real BPE/32k
tokenizer validation against the teacher vocabulary and held-out perplexity
evaluation of the distilled student, as tracked in the status and training
docs.
