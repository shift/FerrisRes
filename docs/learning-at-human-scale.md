# Learning at human scale

Status: **design thesis, 2026-12-19.** This is the direction, not a measured
result. What exists today is listed at the end; nothing here claims a validated
checkpoint.

## The thesis

FerrisRes is built for a human scale of model, not a datacentre scale. The bet
is that a small model that *knows how to learn* beats a very large model that is
merely broad: when it meets something new it acquires it, consolidates it into
its own weights, and stays small. Generality then comes from the process, not
from the parameter count.

A model that needs to know everything must be huge and is therefore mediocre at
most things. A model that can learn the small subset actually required can be
genuinely good at it.

## The loop

1. **Acquire** - the new skill or fact arrives (data, a tool, a teacher, a
   correction).
2. **Practice** - it is used, checked and corrected. Verification is part of
   learning, not an afterthought.
3. **Consolidate** - the update is folded into the model (adapters,
   distillation, replay), not left sitting in a context window.
4. **Forget** - replay and decay keep the old competence and drop what is not
   needed, so consolidation does not become accumulation.
5. **Keep the base** - the base model does not grow per item; it gets better at
   the loop itself.

This is the difference between *retrieval* (read it again next time) and
*learning* (the weights changed). RAG is the first; this is the second.

## Why not a trillion parameters

- **Cost**: training and serving scale with size; a household-scale deployment
  cannot pay it.
- **Mediocrity**: a model spread over everything is good at little.
- **Plasticity**: a huge frozen model is hard to update; a small one can be
  re-trained and consolidated cheaply.
- **Data**: there is not a trillion parameters' worth of *your* data.
  Specialisation is where the marginal value is.

## What this changes in the engine

- Learning is a first-class runtime path (adapters, self-training,
  distillation), not something bolted onto inference.
- Memory is part of the model: episodic memory, concept memory, replay and
  consolidation.
- Experts are swappable competence sockets: the base stays small and the
  competence is attached, then consolidated.
- The development path is split: existing models serve as teachers and experts
  while the native base is being built.

## What is not proven yet

- No validated shipping checkpoint for the native model.
- Consolidation is experimental; its effect on held-out competence is not yet
  measured.
- The external-expert socket is a prototype; the adapter-capacity question (can
  small adapters store facts, or only steer?) is open.
- The T4 training gates (real shape, seq-4096 two-rank, a 20-minute run) are
  open.

## Where the pieces live today

- `src/inference/consolidation.rs` - sleep-like memory replay.
- `src/inference/episodic_memory.rs`, `concept_memory.rs` - experience storage
  and retrieval.
- `src/training/` - f32/ternary trainers, adapters, distillation.
- `docs/roadmap.md` - the milestones and queued research this thesis implies.
- `docs/learning-theory.md` - the separate question of how the model tutors
  children, which is not this document.
