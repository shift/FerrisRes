# Distributing a base: the bundle, and fine-tuning someone else's data

If other people are to fine-tune this model, three things must exist that do not
exist yet: a **portable bundle**, a **dataset format**, and a **serving path that
selects an adapter**. Two of the three are partly built.

## The bundle — the unit of "exact copy"

```
<name>/
  model.safetensors        tensors, deterministic order, no timestamps
  config.json              architecture and shapes
  tokenizer.json           the exact tokenizer
  chat_template.jinja      how a turn is rendered
  manifest.json            sha256 per tensor, total params, dtype, bundle hash
  LICENSE / NOTICE         and the scope: personal use, not distributed
```

What exists: `export` already writes `safetensors` + a config JSON. What is
missing: **tokenizer, template, and the manifest**. A copy without them cannot
render a prompt, and tokenisation differences change behaviour silently — the
worst kind of difference, because nothing errors.

Acceptance: two exports of the same checkpoint are **byte-identical**; a verify
command recomputes every per-tensor hash and fails on one altered tensor; the
bundle's own template is what the server uses, not the repository's.

## What "exact copy" does not mean

It does not mean the artefact is small. **Ternary export still writes f32**
(445–483 MB). The ~27 MB packed artefact is the point of a ternary model and it is
not built. Until it is, every bundle is 16× larger than the architecture implies,
and a dataset of adapters is cheap while a directory of base copies is not.

## Fine-tuning a bundle, inside FerrisRes

```
ferrisres adapt  --base <bundle> --data <jsonl> --rank 8 --out <adapter>
                 --eval <held-out> --general <held-out>
                 --min-gain 0.02 --max-regression 0.01
ferrisres merge  --base <bundle> --adapter <adapter> --out <version-dir>
ferrisres serve  --bundle <version-dir>          # POST /v1/chat/completions
ferrisres adapt revert <adapter>                 # delete = rollback for an unmerged adapter
```

The adapter file records `base_sha`, dataset `sha256`, rank, target projections and
**both** eval numbers, so an adapter is attributable without consulting a database.
The gate refuses to write one that fails either measurement.

Rank 8 on 768-wide projections is ~12 k parameters per matrix, ~400 k across eight
layers — about **0.4 % of the base**. That is why an adapter bank is practical:
many per model, each scored, each revertible, a few MB each.

## Dataset format

One JSON object per line, the same shape the harness already produces:

```json
{"messages":[{"role":"system","content":"…"},
             {"role":"user","content":"…"},
             {"role":"assistant","content":"…"}]}
```

plus optional `tools` (the granted set) and `meta` (`licence`, `consent_basis`).
Rendered with the bundle's template and tokenizer — never the repository's — and
refused if a record carries personal data without a consent basis.

## QLoRA against a ternary base

The base stays quantised and frozen; the adapter is f32 low-rank and is the only
thing with gradients. That is cheaper than full fine-tuning and it is the only
affordable path at 111 M: a full run is 16–41 GPU-hours, an adapter is minutes.

What it cannot do: add knowledge. At this size an adapter shifts behaviour —
register, refusal calibration, tool format — and ten examples of a fact produce an
adapter that recites those ten and erodes arithmetic.

## The behavioural recipe that is affordable

Fine-tune **attention projections only**, leaving embeddings, MoE and norms frozen.
At 111 M those are ~9 M of 110.7 M parameters — about **8 % of a full run**. It is
the cheap loop for "stop over-checking", "say I don't know, let me check", and
German formal register.

Acceptance: the target behaviour improves on its eval while a general held-out loss
moves less than a stated tolerance; the artefact records which tensors were
trainable.

## Publication

Only artefacts whose corpus is `release_ok` may be published. The corpus policy is
two-scope (`release` / `research`) and a public release is a **filtered rebuild**,
never a re-ingest. Personal-use weights are not distributed; a public model is a
separate decision with its own corpus audit, and the recorded provenance is what
makes it a rebuild rather than a re-scrape.
