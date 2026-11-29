# OpenSCAD support

Date: 2026-11-29. Status: **designed; one prerequisite missing.** OpenSCAD is a stated personal
use ("always needing help with my OpenSCAD"), so it belongs in the corpus and the eval suite — but
the harness cannot do AST-level work on `.scad` files yet.

## The prerequisite: a grammar

`agentic-loop-ast` currently ships WASM grammars for **rust, python, go, javascript, typescript**.
There is no `tree-sitter-openscad.wasm`, so `ast_outline`, `ast_query` and `ast_edit` have nothing
to parse. Two options, in order:

1. **Add the grammar** — build a community `tree-sitter-openscad` to WASM and register it like the
   others. It is the only route to AST-level editing for `.scad`.
2. **Until then**, treat `.scad` as text: `file_read`/`file_edit` plus the CLI oracle below. That
   works, it is just not structural — and the model must not be told it has AST tools it lacks.

## The oracle we already have

OpenSCAD's CLI is an exact, deterministic judge:

```bash
openscad -o /tmp/out.stl model.scad   # exit code + parse/render diagnostics on the console
```

That yields two high-value slice shapes with no teacher:

| shape | label |
|---|---|
| **error → fix** | the console diagnostic and the change that makes the model render |
| **render result** | exit code, and whether the mesh is non-empty |

## Slice: `openscad`

| shape | content | source |
|---|---|---|
| valid models | modules, functions, CSG primitives, transforms, `$fn` usage | generated, plus permissive (CC0/MIT) collections |
| error pairs | broken model → diagnostic → minimal fix | produced by running the CLI on deliberately broken models |
| intent → code | "a bracket 40 mm wide with two M3 holes 30 mm apart" → a model that renders | generated, verified by the CLI |
| AST pairs | outline/query/edit, **only after the grammar lands** | derived from the valid models |

Target ~10–20 M chars. Small on purpose: the value is the shape of the loop, not volume.

## Licence note

OpenSCAD itself is GPL-2.0 and its bundled examples are GPL — do **not** ingest them. Generate the
models, or take only CC0/MIT `.scad`, recording the licence per record like every other slice.

## Evaluation

An `openscad` bench tier, exact where possible:

1. **renders** — exits 0 and yields a non-empty mesh;
2. **diagnoses** — given a broken model, names the failing construct (exact-match on the
   diagnostic's key term);
3. **intent** — given dimensions in prose, produces a model that renders and whose bounding box is
   within tolerance of the stated size (the CLI reports the bbox, so this is measurable);
4. **AST tiers** only once the grammar exists.

## Why OpenSCAD is a good second domain

It gives the "read the error, revise" capability a domain where feedback is fast, deterministic and
geometric — three properties most code errors do not have.
