# Hybrid 3:1 linear attention (decision A1): implementation status

This is the plumbing that lets a model replace three of every four
full-attention layers with a Gated-DeltaNet-class linear-attention layer whose
state is constant in context length. It is **not** a quality result: no run here
compares validation loss against the all-attention baseline.

## What is implemented

- `src/model/linear_attention.rs`: f32 CPU forward, exact adjoint backward, a
  `AttentionKind` (`Full` / `Linear`) and an `AttentionPattern` (`Full` /
  `Hybrid3To1`).
- `F32Config::attention`: defaults to `Full`, so an existing checkpoint keeps
  its architecture and logits. `Hybrid3To1` selects layers 0,1,2 linear,
  3 full, 4,5,6 linear, 7 full, and so on.
- The f32 trainer's forward and backward branch per layer. Linear layers reuse
  the layer's `q`/`k`/`v`/`o` projections and norms, and add one
  `[hidden, 2 * num_kv_heads]` gate tensor (`alpha`, then `beta`). No RoPE is
  applied on a linear layer.
- Checkpoint format version 4 carries the attention pattern. Versions 1–3 are
  read as full attention. A resume with a different pattern is a named
  architecture mismatch.
- `ferrisres train --hybrid-linear-attention` selects the pattern.
- `CpuTokenGenerator` (cached decode) refuses a hybrid model with
  `Unsupported`, naming `hybrid_3_to_1_linear_attention`; it never runs full
  attention over an empty cache.
- Export refuses a hybrid checkpoint with `hybrid_attention_not_exportable`
  until the CPU inference checkpoint has constant-state layers.
- `--device gpu` refuses a hybrid configuration with `Unsupported`, naming
  `hybrid_3_to_1_linear_attention`. The GPU trainer has no linear-attention
  kernel; before this refusal it uploaded the gate tensors, never read them,
  trained full attention and wrote a v4 checkpoint labelled with the requested
  pattern. `quantize_for_inference` refuses a hybrid model for the same reason:
  the ternary inference format has no linear state or gate tensors.

## State size

Per linear layer the running state is
`num_kv_heads × head_dim × head_dim` f32 values. For the 111 M shape
(8 stored layers, 1 KV head, head_dim 48) that is:

- 2,304 f32 = **9,216 bytes (9 KiB) per linear layer**;
- 6 linear layers = **55,296 bytes (54 KiB) per sequence**.

It does not depend on the number of tokens. The backward cache stores one
state per token; that is training activation memory, not the inference state.

The update unit-normalises `k` before the delta rule. Without that, the
transition is `alpha I - beta k kᵀ` with `||k||² ≈ head_dim`, whose eigenvalue
can exceed 1 and make the state grow instead of contract.

## Tests

- `linear_attention_state_is_constant_in_sequence_length`
- `linear_attention_matches_the_reference_recurrence`
- `linear_attention_is_causal`
- `linear_attention_gradient_matches_finite_differences`
- `a_3_to_1_hybrid_config_builds_and_runs_a_step`
- `full_attention_default_is_unchanged`
- `hybrid_attention_decode_is_refused_by_name`
- `hybrid_attention_checkpoint_round_trips_at_version_4`
- `gpu_training_refuses_the_hybrid_pattern_by_name`
- `gpu_training_still_accepts_full_attention`
- `a_refused_hybrid_gpu_run_writes_no_checkpoint`

## Training smoke (observation only)

A single short run on a synthetic, highly repetitive 465 k-byte text corpus:

- shape: 4 stored layers, hidden 64, 4 heads / 1 KV head, head_dim 16,
  intermediate 128, 157,508 parameters, tied head, 3 linear + 1 full layer;
- 100,352 tokens (98 steps × 8 windows × 128 tokens), f32, debug build;
- loss 5.672740 at the first logged step, 0.149169 at step 98/98, still falling;
- about 144 tokens/s, forward ≈ 2.4 s and backward ≈ 4.7 s per step.

This is an observation about one run, not a comparison: there is no
all-attention baseline at equal tokens here, and the corpus is synthetic and
easily memorised. It does not say anything about quality or long-context
behaviour.

## Not implemented

- A GPU kernel. Only the f32 CPU path exists.
- Chunked / sub-quadratic training backward. The current backward keeps one
  `d × d` state per token.
- Hybrid inference (prefill and decode) in `CpuBlockAttnResModel` and the CPU
  generator; decode refuses by name.
- Export of a hybrid checkpoint to the CPU inference format; it refuses by
  name.
- Any comparison of loss or context quality against full attention. That needs
  the separate 5–20 M-token run named in `docs/architecture-adoption.md`.
