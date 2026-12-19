# AST fluency

Date: 2026-11-29. Status: **designed; slice not yet generated.** Every FerrisRes model is used
through agentic-loop, which exposes `ast_outline`, `ast_parse`, `ast_query`, `ast_node_read` and
`ast_edit` (`agentic-loop-ast`, tree-sitter grammars). If the models cannot use those well, the
harness's best tools are dead weight.

## What "understands AST at a high level" means

Five skills, each with a **deterministic** check because the tool output is the label:

| skill | task | check |
|---|---|---|
| **outline** | from a file, name the symbols, kinds and ranges | exact match against `ast_outline` |
| **locate** | map a symptom (failing test, compile error, stack frame) to a node | node id/range matches what `ast_query` returns |
| **read** | describe a node's body without dumping the file | the quoted span is a substring of `ast_node_read` |
| **edit** | express a change as a node replacement, not a whole-file rewrite | `ast_edit` applies and the result parses |
| **predict** | say what an edit does to the tree (new symbols, moved ranges) | re-running `ast_outline` after the edit |

The last is the interesting one: predicting the tree after a change separates "can call a tool"
from "understands structure".

## Why this slice is cheap and exact

The **tools are the oracle**. Run them over real code and record `(input, call, output)` triples —
no teacher, no judging. Generation is fast and licence-clean if the sources are ours or permissive
(`rust-lang/rust` MIT/Apache, nixpkgs MIT, agentic-loop, ferrisres). The corpus cannot contain a
label the tool disagrees with, exactly as the grounded-answers slice cannot contain a citation its
checker rejects.

## The `ast-operations` slice

| shape | content | scale |
|---|---|---|
| outline | file → ordered symbol list with kinds and ranges | thousands of files |
| query | file + selector → matching nodes | derived |
| read | file + node → exact node text | derived |
| edit | file + intent → a node replacement that applies cleanly | hundreds, seeded then varied |
| predict | file + edit → resulting outline | derived from edit pairs |

Target ~40–60 M chars, spanning Rust, Nix and one scripting language so the model does not learn a
single grammar's shape.

## Tokenizer consequence

AST work is identifier- and punctuation-dense. Before scaling, run `ferrisres tokenizer fertility`
on a Rust and a Nix file with the current 32k tokenizer. If fertility is materially worse than on
prose, a code-aware 32k variant (`frs-s-code`) earns its own card — identifier overhead is paid
twice, once in the prompt and once in the training window.

## Evaluation

An `ast` bench category, exact-match, three tiers: outline/locate on unseen files; edit that must
apply **and** parse; prediction matching the tool's post-edit outline. Gate: ≥ 90 % exact on tiers
1–2, prediction correct on the seeded edit set. No aggregate score.

## Why every tier, not just the flagship

Nano is a router and tool selector; choosing `ast_edit` over `file_write` for a structural change
is exactly the decision a router makes. AST fluency is the vocabulary the harness speaks.
