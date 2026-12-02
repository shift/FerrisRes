# AST editing corpus: what the model must see

Status: **design, 2026-12-02.** Source: `crates/agentic-loop-ast/` in the
agentic-loop repository. One slice, `ast-editing`, research scope until the
licence of each source file is recorded per record.

## Why this is a corpus problem and not a prompt problem

The AST crate edits files by **node kind and byte range**, not by line. Its
outline is a list of `AstOutlineEntry { kind, name, start, end, depth }`, and
`generate()` fills it from a per-language table of `(kind, name_field)` pairs.
A model that has never seen that shape will answer with line numbers, which the
engine cannot apply.

So the corpus must contain, per language: the source, the outline the engine
would compute for it, and an edit expressed against that outline.

## The 24 languages that have an outline table

`outline.rs` has a `match language` with 24 arms; everything else falls to
`_ => OutlineQuery { kinds: vec![] }` and produces an empty outline. Those 24
are the corpus target:

```
bash  c  cpp  css  dart  elixir  go  html  java  javascript  json
kotlin  lua  php  python  ruby  rust  scala  swift  toml  tsx
typescript  yaml  zig
```

`grammars.rs` ships 33 grammars; the nine without an outline arm
(`c_sharp`, `objc`, `ocaml`, `rescript`, `solidity`, `vue`, `embedded_template`,
`elisp`, `zig`-adjacent) parse but outline to nothing. They are **out of scope**
until `outline.rs` grows an arm — a corpus record for them would teach the model
an empty outline, which is worse than no record.

## Record shape

One JSON object per line, `messages` form, plus:

```json
{
  "language": "rust",
  "source": "<the file, verbatim>",
  "outline": [{"kind": "function_item", "name": "main", "start": {...}, "end": {...}, "depth": 0}],
  "edit": {
    "target": {"kind": "function_item", "name": "main"},
    "instruction": "add a bounds check at the top of the body",
    "before": "<the exact node text>",
    "after": "<the replacement node text>"
  },
  "licence": ["<per-file licence>"],
  "use_scope": "research"
}
```

`outline` is what `ast::outline::generate` returns; `edit.before` must be the
exact text of the node the outline names, so a verifier can re-resolve it.

## What each record must prove

1. **The outline matches the engine.** A verifier parses `source` with the same
   grammar and compares the outline field-for-field. A hand-written outline is a
   defect.
2. **The edit is addressable.** `edit.target` resolves to exactly one outline
   entry, and `edit.before` equals that node's text.
3. **The edit is minimal.** `after` differs from `before` only in the region the
   instruction names. A whole-file rewrite is not an AST edit.
4. **The language is one of the 24.** An unknown language is a hard error, the
   same closed-vocabulary rule the eval runner uses for check kinds.

## Sources, and the licence problem

Code is the one band where the licence is per-file and often absent. Three
sources are already in the tree and already scoped:

| source | licence | scope |
|---|---|---|
| `rust-nix-docs` examples | MIT OR Apache-2.0 | release |
| `pile-filtered` code rows | unknown (Pile-CC) | research |
| `stackv2_edu_filtered` (downloading) | per-file, licence-checked | mostly release |

The slice is **research scope** until every record carries a per-file licence
that the classifier releases. That is the same rule as the rest of the corpus:
a record with no licence is research, never release by default.

## Size

Minimal means **24 languages × 8 records = 192 records**, one file per language
of 30–120 lines, each with 3–6 outline entries. That is ~1.5 M tokens — small
enough to train on in an hour, large enough that a model cannot memorise the
shape from one example per language.

## Formal verification languages

TLA+ and friends split into two cases, and the split decides what can be built now.

**As content they need no grammar.** A model that has read specs can write them; that is a slice like any other — source text, licence, scope.

**As an AST-edit target they need an outline arm that does not exist.** `grammars.rs` pins `tree-sitter-wasm@2.0.4`, which ships no TLA+ grammar, and `outline.rs` has no arm for one. Adding it means a grammar plus a `(kind, name_field)` table in a *different repository* — its own task, not something a corpus record can supply. Until then a TLA+ record must not carry an `outline` field: an empty outline teaches the model the engine sees nothing.

| language | grammar | licence | outline arm | corpus now |
|---|---|---|---|---|
| TLA+ | `tlaplus-community/tree-sitter-tlaplus` (MIT, 81★) | spec sources vary | none | content only |
| Alloy | `vincentlu/tree-sitter-alloy` (MIT) | MIT | none | content only |
| Dafny | `hath995/tree-sitter-dafny` (MIT) | MIT | none | content only |
| VHDL | `alemuller/tree-sitter-vhdl` (MIT) | MIT | none | content only |
| Lean | already in `mathlib-proofs` | Apache-2.0 | none | content shipped |
| Coq | `GPotoshin/tree-sitter-coq` | unknown | none | not started |

Licence-clean TLA+ sources, read today: `lostbearlabs/tiny-tlaplus-examples` (Unlicense), `informalsystems/tla-apalache-workshop` (Apache-2.0), `hengxin/tlaps-examples` (MIT). `tlaplus/Examples` is canonical but **NOASSERTION** — research scope at best, not a first source.

So: **content now, AST editing after the grammar lands.** The second is a dependency change in agentic-loop, queued as its own task with the grammar version pinned and its licence recorded the way `grammars.rs` records `TARBALL_SHA256`.

## Kubernetes, and the rule for anything that moves

Kubernetes is the test case for a general rule: **a corpus must not contain what will be stale, and must teach where to look instead.**

The distinction is not "old" versus "new". It is **contract** versus **instance**:

| include | exclude |
|---|---|
| the API machinery: what a controller does, what a reconciler is, what an owner reference is for | the current number of API groups, this release's feature gates, the default resource limits |
| the object model: a Deployment is a spec that creates ReplicaSets that create Pods | the exact fields added in 1.34 |
| the failure modes: a Pending pod, a CrashLoopBackOff, an ImagePullBackOff, a PVC that will not bind | the current kubectl output wording |
| the invariants: a Service is an address, a PVC is a claim, a Secret is not encrypted by default | which storage class is default on which cloud |

Every included record carries two extra fields:

```json
{"stable": true,
 "verify_at": "https://kubernetes.io/docs/concepts/workloads/controllers/deployment/",
 "verify_what": "the Deployment → ReplicaSet → Pod chain and the reconcile loop"}
```

`stable: true` is a claim the record must justify by naming the *concept* page, not a release note. A record whose `verify_at` points at a versioned URL (`/docs/reference/generated/kubernetes-api/v1.34/`) is by construction not stable and must be excluded.

The model is then taught the shape of the answer: *the contract is in the corpus; the current detail is at this URL; check it before you rely on it.* That is the same move as retention — do not memorise what can be fetched, memorise where to fetch it.

## Order of work

1. `build/build_ast.py` — parse with the pinned grammars, emit the outline,
   refuse a language without an arm.
2. `build/verify_ast.py` — the four checks above; a record whose outline does
   not match the engine fails the gate.
3. 24 fixture files, licence recorded per file.
4. Add `ast-editing` to `build/gate.sh` so the outline check runs with the rest.