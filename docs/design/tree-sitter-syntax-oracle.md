# Tree-sitter syntax oracle

Status: **design + first increment, 2027-01-02.** Branch
`feat/tree-sitter-syntax-oracle`. This document is the reference point for the
work; it is written before the implementation so later increments have a fixed
contract to check against. It claims no validated checkpoint and no measured
quality gain — the oracle is a deterministic syntax signal, not a learned one.

## Why

The model must be able to check whether a code snippet is syntactically valid,
**including in languages it is weak in**, and that check must be usable inside
the training loop and the sleep/dreaming consolidation path, not only as an
agent tool.

Today the syntax signal is weak. `mirror_test.rs::check_syntax` runs the
embedded brace-balancer WASM (`wasm_sandbox::embedded_syntax_checker_wasm`),
and the shared fallback `lsp_tools::fallback_syntax_check` only counts
braces/parens/brackets for rust/python/c. That misses real syntax errors and
covers almost no languages. A tree-sitter grammar gives a real parse tree and
therefore a deterministic, language-agnostic validity signal that does not
depend on model competence.

The governing rule this serves is in `docs/learning-at-human-scale.md`:
*verification comes before consolidation — a wrong but plausible answer is
never learned.* The oracle is that verification gate.

## Why statically-linked grammars (portability)

The goal is to keep FerrisRes portable. The options were weighed:

| option | portability | cost |
|---|---|---|
| `tree-sitter-loader` crate | **poor** — it *locates, builds and loads grammars at runtime*: needs grammar repos on disk, a C compiler at runtime, and platform-specific `.so` loading (`libloading`) | runtime parser-management machinery FerrisRes does not need |
| reuse nvim-treesitter's `.so` | medium — native, but ABI must match (13–15) and the artifacts are platform-specific; couples us to a Neovim install | ABI/platform coupling |
| **statically-linked grammar crates** | **good** — `cc` compiles each `parser.c` into the binary at build time, per target; one self-contained binary per platform, no runtime deps, no Neovim, no ABI mismatch | binary size per grammar; rebuild per target (already FerrisRes's model) |
| WASM grammars | good *artifact* portability (compile once, run anywhere) | the official `.wasm` are web-tree-sitter/wasmtime side-modules, not standalone `parse(ptr,len)->i32`; a freestanding build is real engineering |

This increment uses **statically-linked grammar crates**: they match
FerrisRes's existing five-platform-binary CI model and add no runtime
dependency. WASM remains the option if artifact-level portability *and* the
zero-trust sandbox are both required later.

### Trust note

A statically-linked grammar runs **in-process (no sandbox)**. That is
acceptable here because the grammars are curated third-party sources compiled
by us at build time — a different trust class from the model-generated /
untrusted code the wasmi sandbox exists for. The sandbox stays the path for
untrusted tools; the oracle is a trusted, build-time dependency. If a future
requirement treats parsers as untrusted, move to the freestanding-WASM path.

## The non-differentiability constraint

A tree-sitter parse is discrete and non-differentiable. It is **not** a layer
in the forward pass and cannot be compiled into the in-weights bilinear machine
(`src/in_weights_wasm.rs`, which has no control flow and 256 bytes of memory).
"Expose it in the layers" therefore means: run the oracle, then **inject or
consume its output** through an existing hook. The three surfaces are:

1. **Sleep/dreaming (consolidation)** — validity feeds
   `consolidation.rs`'s `EpisodeSummary.quality_score` / gates `strengthen`
   before an episode is consolidated. Best fit, smallest work.
2. **Training loop** — validity is a reward/filter via the existing
   `lsp_tools::compiler_error_loss`, `per_line_loss`, and
   `mirror_test::importance_weights`. There is no RL trainer today and no
   gradient through a parse, so the honest mechanisms are reward-weighted /
   importance sampling, or filtering self-generated ("dreamed") snippets into
   valid SFT/distillation targets.
3. **Inference** — a `NestedModel` (`src/model/nested.rs`) that returns a
   validity feature vector blended into HC stream 0, or a composable head
   (`head_dispatcher.rs`). A learned side-channel, not a parser layer.

## This increment (contract)

Deliver the oracle and make it actually used, with zero change to the default
build:

- `Cargo.toml`: optional `tree-sitter` + grammar crates behind a new
  `tree-sitter-oracle` feature (uses `dep:` syntax). Languages match the set
  `wasm_parse` already advertises — rust, python, javascript, typescript, c,
  go, java.
- `src/inference/tree_sitter_oracle.rs`: always-present module (the
  `vision_tool` opt-in pattern). Public API:
  - `validate(code: &str, language: &str) -> Option<Vec<Diagnostic>>`
    - feature **on**: parse with the matching statically-linked grammar, walk
      for `ERROR`/`MISSING` nodes, return `Some(diagnostics)` (empty = valid).
      Returns `None` for an unsupported language so the caller falls back.
    - feature **off**: always `None` (callers keep existing behaviour).
  - Reuses `lsp_tools::{Diagnostic, DiagnosticSeverity}` so
    `compiler_error_loss` / `per_line_loss` work unchanged.
- Wiring (minimal, gated): `lsp_tools::fallback_syntax_check` tries the oracle
  first when the feature is on; the existing brace checks remain the fallback
  for unsupported languages and for the feature-off build. This upgrades the
  `wasm_parse` tool's real path (no external modules ship, so it uses the
  fallback) with no behaviour change when the feature is off.
- Unit tests gated on the feature: valid/invalid rust + python, unsupported
  language returns `None`, and a feature-off stub test.

### Explicitly NOT in this increment (follow-ups)

- Consolidation verification gate (surface 1).
- Training reward-weighting / valid-snippet filtering (surface 2).
- Nested-model validity blend / grammar head (surface 3).
- Routing `mirror_test.rs::check_syntax`'s primary path through the oracle
  (it currently prefers the brace WASM); only the shared fallback is wired now.
- Semantic validation (types, execution) — the oracle is syntax-only.

## Acceptance / verification

- Default build unchanged: `cargo check --no-default-features --features vulkan`
  must pass with the feature off (CI's exact invocation).
- Feature build: `cargo check --no-default-features --features vulkan,tree-sitter-oracle`
  and `cargo test --lib --no-default-features --features vulkan,tree-sitter-oracle`
  for the oracle tests.
- `cargo fmt` and `cargo clippy -- -W clippy::correctness -W clippy::suspicious`
  clean for the touched code.
- Honesty rule (as in `scripts/verify-ferrisres.sh`): no claim of a passed suite
  without the suite actually running for the exact SHA.

## Reproduce

```sh
cargo check --no-default-features --features vulkan,tree-sitter-oracle
cargo test  --lib --no-default-features --features vulkan,tree-sitter-oracle tree_sitter_oracle
```
