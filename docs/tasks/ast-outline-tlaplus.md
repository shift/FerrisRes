# TLA+ parses today; it does not outline

Status: **ready** — a two-repository change, sequenced after
`docs/ast-editing-corpus.md` (which fixes the record shape) and independent of
every open FerrisRes task. No FerrisRes code changes.

## The observation

`agentic-loop-ast` reads languages from a directory, one `.wasm` per language,
and derives the language name from the file name
(`AstEngine::load_languages_from_dir` → `engine.rs`). `GrammarSet::from_languages`
**keeps unknown names on purpose** — its doc comment says so, "the caller may be
provisioning a grammar that exists on disk but not in this package" — and
`grammar_filename()` falls back to `tree-sitter-<language>.wasm` for a language
that has no `GRAMMARS` entry.

So dropping `tree-sitter-tlaplus.wasm` into
`~/.local/share/agentic-loop/grammars/` and asking for language `tlaplus`
already reaches the parser today, without editing the crate. *Read, not
executed* — the claim comes from `engine.rs`, `grammars.rs:136` and
`grammars.rs:159`, and the helper build that would execute it was not run.

What is missing is `outline.rs`. Its `match language` has 24 arms and
`_ => OutlineQuery { kinds: vec![] }`. A TLA+ file therefore parses and outlines
to **nothing**, which is the one case the corpus spec forbids recording: an
empty outline teaches the model that the engine sees nothing.

## The change

Three parts, in dependency order.

### 1. A third pinned asset, because the package cannot supply it

`tree-sitter-wasm@2.0.4` ships 105 grammars and none of them is TLA+ (checked
against its `?meta` file list: 684 files, no `tla`/`alloy`/`dafny`/`vhdl`/
`coq`/`lean` grammar). `grammars.rs` pins that tarball by `TARBALL_SHA256` and
verifies it before extraction; a grammar from anywhere else needs the same
treatment, not a second unscanned download path.

The npm package `tree-sitter-tlaplus@1.5.0` **does** ship
`tree-sitter-tlaplus.wasm` (4,878,089 bytes, sha256
`40e066a8cf25a4415dbb5340bb401c80aa96837d05ee2710b00ae951b046b22c`), and it is
**not usable as-is**: the module carries a `dylink` section and `env` imports,
the exact legacy shape `grammars.rs` documents as unloadable in tree-sitter
0.26's `WasmStore` (it is the reason the crate rejected `tree-sitter-wasms`
entirely). Expected to fail on load; **not executed**, because that build was
not run.

So part 1 is a build step with a recorded provenance:

1. pin `tlaplus-community/tree-sitter-tlaplus` at a commit (MIT, `LICENSE` in the
   package);
2. build `bindings/rust` or `src/`, targeting `wasm32-wasip1`, with the same
   `tree-sitter-cli` version that produced the working package — the version is
   the thing that makes a module loadable, so it is pinned in the task, not
   inferred from whatever `cargo install` resolves to today;
3. load the result in a test **before** committing the sha256; a module that
   cannot be instantiated is a failure, not an asset;
4. record the built file's sha256 and the CLI version beside it, the way
   `TARBALL_SHA256` is recorded.

If step 3 cannot be made to pass, the task ends there and TLA+ stays
content-only. That is a valid outcome; a hand-written outline is not.

### 2. The `GRAMMARS` entry and the outline arm

`GRAMMARS` gains one line:

```rust
Grammar::new("tlaplus", "tree-sitter-tlaplus.wasm"),
```

`outline.rs` gains one arm, derived from the grammar's own
`src/node-types.json` (273 named types) rather than guessed:

```rust
"tlaplus" => OutlineQuery {
    kinds: vec![
        ("module".into(), Some("name".into())),
        ("operator_definition".into(), Some("name".into())),
        ("function_definition".into(), Some("name".into())),
        ("theorem".into(), Some("name".into())),
        ("variable_declaration".into(), None),
        ("constant_declaration".into(), None),
        ("recursive_declaration".into(), None),
        ("instance".into(), None),
        ("assume_prove".into(), None),
        ("local_definition".into(), None),
        ("use_body".into(), None),
        ("pcal_algorithm".into(), Some("name".into())),
    ],
},
```

Field names were read from that file: `module.name`, `operator_definition.name`,
`function_definition.name`, `theorem.name` and `pcal_algorithm.name` exist;
`variable_declaration`, `constant_declaration`, `recursive_declaration`,
`instance`, `local_definition` and `use_body` have no `name` field, so their
entries carry `None` exactly as `c`'s `function_definition` does. PlusCal is
included because `pcal_algorithm` is a named top-level item and PlusCal is how
most readers first meet TLA+.

**A name field that does not exist is a silent `None`,** which is why the test
in part 3 reads `node-types.json` rather than trusting this list.

### 3. The test

Name it `tlaplus_arm_matches_node_types`, in `outline.rs`'s test module.

1. Load the pinned `src/node-types.json` (committed as a fixture, so the test
   needs no network) and assert every `(kind, Some(field))` in the arm names a
   type that exists **and** has that field.
2. Parse a small TLA+ fixture — a `MODULE … EXTENDS … VARIABLES … op == …`
   file with at least four outline entries — and assert one entry per expected
   kind with the expected name.
3. Assert `generate()` for a language with no arm still returns an empty vector,
   so the new arm did not change the `_` behaviour.

## Consequence for the corpus

`docs/ast-editing-corpus.md` keeps TLA+ at **content only** until this lands.
The `stable-concepts` slice already carries TLA+ records with no `outline`
field, and `verify_stable.py` rejects an `outline` on any language outside the
24 — so the corpus is consistent on both sides of this change and does not need
editing when it lands. Widening `verify_stable.py`'s allowed list to 25 is a
separate, corpus-side edit made only after the arm is merged and tested.

## What would make this wrong

- The prebuilt wasm loads after all, and the `dylink` rule in `grammars.rs`
  applies only to the 0.20.x tarballs. Then part 1 collapses to a pin plus a
  sha256, and the task gets shorter. Test it first; do not assume the rule holds
  for a module from a different publisher.
- `tree-sitter-tlaplus` 1.5.0 targets an ABI that the pinned tree-sitter cannot
  speak, in which case pin an older release or a commit, not the latest.
- Another TLA+ grammar fork exists with a modern build. Prefer it only if its
  licence and maintenance are at least as good; MIT and 81 stars is the bar the
  current choice sets.
