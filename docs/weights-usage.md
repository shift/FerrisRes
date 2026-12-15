# Weight usage reports and offline weight edits

Status: **design, 2026-12-12.** This document specifies a contract. On this
branch no report sink, `/native/v1` route or edit writer exists.
`docs/overlay.md` lives on `feat/overlay-gate`; it is the load-time counterpart
and is referenced wherever the two contracts meet.

## 1. Why

A request does not read a model. It reads a small, structured subset of one
checkpoint:

| weight group | when it is read | granularity |
|---|---|---|
| `embed_tokens` | once per prompt and generated token | the token's row, not the table |
| attention `q`/`k`/`v`/`o`, Q/K/V norms, post-attention norm | every layer, every visit | whole tensors |
| FFN norms and layer scalar | every layer, every visit | whole tensors |
| MoE router | every MoE layer, every visit | the router matrix |
| expert `gate`/`up`/`down` | only the `top_k` experts the router selected | whole expert matrices |
| PLE gate/projection/norm | every PLE layer, every visit | whole tensors |
| block-attention-residual projections | at every block boundary | whole tensors |
| `final_norm`, `lm_head` | once per logits computation | all rows today |
| LoRA sidecars | if attached, on their target projections | adapter tensors |

The MoE row is the interesting one: with four experts and `top_k = 2`, half the
expert weights are untouched by a token, and over a short request some experts
may never be selected at all. A report of which experts were selected, how
often, in which layer and visit, is the cheapest useful ledger of the weights a
workload exercises.

That ledger has three uses:

1. **Targeting an edit.** An edit to `layers.3.moe.expert.1.down` can only
   affect requests that select expert 1 in layer 3. The report says whether the
   workload that justified the edit ever does.
2. **Bounding the evaluation.** Only requests whose report names the edited
   span need to be replayed; the rest cannot have observed the delta.
3. **Attribution.** A reviewer can ask which checkpoint, which tensor, which
   elements and which request produced a claim, without a transcript.

Two limits are part of the design, not caveats added later:

- **A read is not a dependency.** Usage says a weight was read. It does not say
  the weight caused the output. Attention and residual paths mix every layer,
  and a hot expert can be redundant while a rarely selected one is decisive.
  Section 7 makes ablation the control that separates the two.
- **The report is local evidence.** It is a file on the serving host or the
  Kaggle evidence directory. It is never uploaded as telemetry, never part of a
  checkpoint, and never read back by the engine.

## 2. The weight id

A weight span is identified by five fields:

```
(checkpoint_sha256, tensor_name, element_offset, element_count, dtype)
```

- `checkpoint_sha256` — lowercase hex SHA-256 of the whole file as served, for
  example the `.safetensors` or `.gguf` file. It is `model_sha256` in the event.
- `tensor_name` — the exact name the checkpoint declares. It is not a
  normalised model name: `layers.3.moe.expert.1.gate` in an FRTRAIN1 export and
  `blk.3.ffn_gate_exps.weight` in a GGUF file are two different tensors even
  when they carry the same expert.
- `element_offset` — the offset in **dequantised elements**, counted row-major
  in the tensor's declared shape. It is never a byte offset.
- `element_count` — the number of elements in the span. The span does not cross
  a tensor boundary.
- `dtype` — the tensor's storage type as the checkpoint declares it: `F32`,
  `F16`, `BF16` for safetensors; `F32`, `F16`, `BF16`, `Q4_K`, `Q6_K`, `Q8_0`,
  … for GGUF. The spelling is the checkpoint's, so it is case-sensitive.

Two examples make the format dependence visible:

```json
{
  "checkpoint_sha256": "9f2c…",
  "tensor_name": "layers.3.moe.expert.1.gate",
  "element_offset": 0,
  "element_count": 18874368,
  "dtype": "F32"
}
```

```json
{
  "checkpoint_sha256": "4a71…",
  "tensor_name": "blk.3.ffn_gate_exps.weight",
  "element_offset": 18874368,
  "element_count": 18874368,
  "dtype": "Q4_K"
}
```

Both name expert 1 of layer 3's gate projection of a 1536 × 12288 expert. The
second names a contiguous slice of a stacked `[in, out, experts]` GGUF tensor;
the first names a whole, separate tensor. A report row that omitted the
checkpoint hash could not tell them apart.

### Why the checkpoint hash is part of the id

1. **Names are only unique inside one file.** Every GGUF has a
   `blk.3.ffn_gate_exps.weight`; every FRTRAIN1 export has a
   `layers.3.moe.expert.1.gate`. Without the file hash, `(tensor, offset)` names
   nothing in particular.
2. **Quantisation changes both the bytes and the values.** Offset 4096 in a
   `Q4_K` tensor is a different stored location from offset 4096 in a `Q6_K`
   tensor of the same shape, and the dequantised values differ. `dtype` alone
   does not bind the artefact: two `Q4_K` files can hold different weights.
3. **An edit is only meaningful against the bytes that were evaluated.** The
   hash turns "the base changed" from a silent corruption into a refusal. This
   is the same rule `ferrisres.overlay.v1` already enforces at load.
4. **Replay and attribution.** A report row must be replayable against the
   checkpoint it came from. If the artefact changes, the old row must not be
   read as describing the new one.

The hash is computed once, before the file is mapped, and the file is opened
read-only. A file mutated in place after hashing has no valid id; the server
must re-hash or refuse, never serve it under the old hash.

Hashing is a full pass over the checkpoint and is a **startup** cost, not a
per-request one: for a multi-gigabyte GGUF it delays the first request by
however long the disk takes to stream the file. Cache the digest keyed by
device, inode, size and modification time; invalidate on any change; re-hash or
refuse a writable checkpoint. The report must never hash the file again on the
request path.

### Who resolves the fields

In a **report or a request**, the server resolves all five fields from its own
tensor table. A request has no field for a tensor name, an offset, a count or a
dtype, and the server does not accept one (section 8, test 4). The caller
cannot choose the coordinate system.

In an **offline edit manifest**, `element_offset` and `element_count` are
present because the manifest describes a mutation, not a request. The verifier
still resolves the tensor's dtype, shape, element count and quant block layout
from the base file; it checks the manifest's numbers against that table and
never trusts them. The offset is an input to a build, not a parameter of a
serving call.

A report's spans are whole tensors or whole expert slices, so the server derives
the offset from the tensor table and the selected expert. It does not report an
arbitrary sub-range chosen by a caller.

An event does not repeat one full id per expert. `(layer, expert, projection)`
is a compact reference into the same tensor table; resolving it yields the full
`(checkpoint_sha256, tensor_name, element_offset, element_count, dtype)` tuple.
That is how a few-kilobyte event stays exact.

A non-contiguous read (an embedding gather, for example) is reported as a count,
not as one id per row. The id form in this section is for contiguous spans and
for edit targets; a per-token row id would make the event larger than the
useful payload.

## 3. The `weights.used` event

`weights.used` is a terminal event on `/native/v1`, emitted once per request
immediately before `done`. It is not emitted per token. It is additive to
`ferrisres.native.v1` and uses the envelope from
`docs/design/native-inference-protocol.md` (`seq`, `ts`, `session_id`, `job_id`,
`type`, `data`).

```json
{
  "type": "weights.used",
  "data": {
    "schema": "ferrisres.weights.used.v1",
    "request_id": "01J9Z6K4T3V8Q2M0",
    "session_id": "s-7f1c",
    "session_id_source": "caller",
    "prompt_sha256": "b6e1…",
    "tokenizer_sha256": "e0c4…",
    "model_sha256": "9f2c…",
    "attention": {
      "pattern": "full_attention",
      "layers": [],
      "block_boundaries": []
    },
    "loop": {"visits": 2, "kv_sharing": "per_visit", "local_window": 0},
    "adapters": [
      {"id": "lora-2026-12-10", "sha256": "0a9d…", "kind": "lora", "merge": "sidecar"}
    ],
    "layers": [
      {
        "layer": 0,
        "ffn": "moe",
        "observations": 1024,
        "num_experts": 4,
        "top_k": 2,
        "expert_ids": [0, 1, 2, 3],
        "expert_counts": [498, 520, 505, 525]
      },
      {"layer": 1, "ffn": "dense", "moe": null}
    ],
    "sampled": true,
    "tokens_observed": 512,
    "window": {
      "phases": ["prefill", "decode"],
      "prompt_tokens": 448,
      "decode_tokens": 512,
      "decode_sampled": 64,
      "sample_every": 8,
      "max_samples": 256,
      "truncated": false
    },
    "coverage": ["prefill_exact", "decode_sampled"],
    "unavailable": [],
    "mtp": {"enabled": false, "draft_tokens": 0, "accepted": 0},
    "report": "emitted"
  }
}
```

| field | type | meaning |
|---|---|---|
| `schema` | string | `ferrisres.weights.used.v1` |
| `request_id` | string | server request or job id |
| `session_id` | string | caller's replay id, or a server-generated one |
| `session_id_source` | `caller` \| `server` | so a generated id is not mistaken for a replay key |
| `prompt_sha256` | string | SHA-256 of the rendered prompt bytes, after templating and before tokenisation. Never the prompt |
| `tokenizer_sha256` | string | SHA-256 of the tokenizer artefact, because the same text tokenises differently across versions |
| `model_sha256` | string | the checkpoint hash from the weight id |
| `served_weights_sha256` | string \| null | optional hash of the materialised weight bytes; `null` with a reason when the backend cannot expose them |
| `attention` | object | session pattern (`full_attention` or `hybrid_3_to_1_linear_attention`), per-layer `full`/`linear` kinds when hybrid, and the block-attention-residual boundaries |
| `loop` | object | `visits`, `kv_sharing`, and the local window; the same weights are applied `visits` times |
| `adapters` | array | adapter id, adapter file hash, kind, and whether it is a sidecar or merged |
| `layers` | array | per-layer FFN kind, observation count, and the MoE expert ledger |
| `sampled` | bool | true if decode positions were subsampled; false means every observed position is counted |
| `tokens_observed` | integer | token positions actually aggregated, after sampling and the cap: prompt positions plus sampled decode positions |
| `window` | object | phases, prompt and decode totals, sampled decode count, interval, cap, whether the cap truncated the window |
| `coverage` | array | which phases are exact, sampled or excluded |
| `unavailable` | array | `{field, reason}` for every field the run could not observe; never zero-filled |
| `mtp` | object | whether speculative drafts ran, and how many were accepted |
| `report` | `emitted` \| `failed` \| `disabled` | the sink's own outcome |

`served_weights_sha256` is optional. With no in-memory merge and a backend whose
weight bytes are stable, it equals `model_sha256`; with a sidecar it still names
the base bytes and the `adapters` block covers the function. With a merged LoRA
(`CpuBlockAttnResModel::merge_lora`) the server cannot hash the result today and
must emit `null` plus `{"field":"served_weights_sha256","reason":
"merged_lora_not_hashed"}`. It must not reuse `model_sha256`, which names the
file that was loaded, not the weights that are serving.

`attention.pattern` is the model's `AttentionPattern`, not a hard-coded value.
The cached decode path refuses `Hybrid3To1` by name today, so a served event is
`full_attention`; the field exists so a path that does serve a hybrid model
reports what it actually ran.

MoE count semantics:

- `expert_counts[i]` is the number of `(token, visit)` positions at that layer
  for which `expert_ids[i]` was in the router's top-k.
- `observations == tokens_observed × visits` for a layer that every visit
  reaches. The stored layer stack is applied once per visit; the weights are the
  same, but the read happens again.
- `sum(expert_counts) == observations × min(top_k, num_experts)` when the
  window is complete and `moe` is not null. The `min` matters because the
  selector clamps `top_k` to the number of experts
  (`CpuMoELayer::top_k_select_with_probs`).
- An expert absent from `expert_ids` was selected zero times; the array omits
  zero-count ids to keep the event small. `num_experts` still states the space.
- Counts are **router selections**, not expert executions. The serial path skips
  an expert whose renormalised weight is below `1e-8`; that is a numerical
  no-op, and the report does not try to hide it. A layer that is not MoE has
  `"moe": null`, not an array of zeros.

Privacy and size:

- There is no token text, no token id, no logit, and no activation vector in
  the event. The prompt is represented only by a hash.
- A prompt hash is not anonymisation. A short or low-entropy prompt can be
  guessed by hashing candidates. Do not publish a report where the prompt
  itself is sensitive; follow `docs/data-retention.md` and the publication
  policy as if the hash were the prompt.
- The event is capped at 64 KiB. If a model has more layers or experts than fit,
  the server keeps the layers with the most observations, sets
  `window.truncated = true`, and adds `{"field":"layers","reason":"event_cap"}`
  to `unavailable`. It does not silently drop a layer.

## 4. Sampling and cost

Three costs are routinely conflated. Only the third is dangerous.

**1. Counting router selections is nearly free.** The CPU MoE selector already
produces `selected_experts` for every token; `forward_prefill` and
`forward_with_routing` compute it and discard it unless a training collector is
attached. A tally is a `num_experts`-wide counter incremented `top_k` times per
layer-visit. For the
111M shape (8 layers, 2 visits, 2 experts) that is 32 increments per token,
against roughly 1.8 × 10^9 multiply-accumulates for the same token. The counting
is not the cost.

**2. Serialising one event per request is cheap.** The object above is a few
kilobytes, written once at `done`. Emitting it per token would turn a 5 kB
request record into hundreds of kilobytes per second and would put report
framing on the decode path; the contract therefore forbids it.

**3. Collecting activations is not cheap, and a per-layer readback is worse.**
The serving decode path does not store activations. The training backward path
does, and `LayerActivations` shows the price: per selected expert and token it
stores `gated`, `upped`, `combined` (`3 × intermediate_dim`) and `input`
(`hidden_dim`). At 12288/1536 that is 153,600 bytes per expert-token; with two
experts, eight layers and two visits it is **4.9 MB per token**, before any
serialisation. At 100 tok/s that is 491 MB/s of extra memory traffic. These are
byte counts derived from the structures, not timings.

The existing `forward_with_routing` collector is also the wrong tool for a
counts-only report: when a collector is present it allocates
`seq × top_k × hidden` expert outputs (12 kB per layer-visit at the 111M shape),
copies the pre-FFN input, and retains the gate logits and probabilities for the
record. It exists for training gradients. A report must use a counts sink, not
that collector.

On the GPU path the issue is a **readback**, not a local copy. The resident
Vulkan path in `src/model/quant_gpu.rs` exists to keep the hidden state on the
device; `docs/vulkan-gguf.md` records the change from seven blocking projection
readbacks per layer to **zero** per-layer readbacks, with one logits readback
and one KV-row readback per forward. A readback is not a memcpy the CPU can
overlap with the next layer: it is a command-buffer copy, `map_async`, and a
device poll, and at one token per forward there is no other work to hide it
behind. Reintroducing one per layer per token for 16 layer-visits means 16
serialised round-trips per token. MoE is not served on that path today
(`supports_full` excludes MoE), so the honest field value there is
`unavailable`, not an invented count.

### Policy

- The report is **off by default**. The server has one policy:
  `weights_usage = off | event | event+file`. A request cannot choose a path,
  an interval or an offset.
- When enabled, aggregate **counters** over all prompt positions (the prefill
  batch already has the selections) and sample decode every `N` tokens.
  `N` is a server setting; `N = 1` is allowed for diagnosis and is expected to
  be slower.
- Cap the sampled decode positions per request with `max_samples` (default 256)
  and cap the event at 64 KiB. Stop at the cap; set `truncated: true`; never
  extrapolate counts. Prompt positions are aggregated exactly and do not count
  against `max_samples`.
- Do not use `forward_with_routing`'s training collector in serving. Add a
  counts sink to the batched prefill and the serial decode path.
- MTP draft forwards are excluded from the counts in v1. They are speculative,
  they are not token positions the caller saw, and including them would make
  the denominator ambiguous. The `mtp` block records the draft and acceptance
  counts so the omission is visible; `coverage` says `draft_excluded`.

### The cost is measured, not guessed

No throughput number for the report appears in this document. The byte and
operation counts above bound the work; they do not measure this host. The
implementation may not claim a cost, or pick a default `sample_every`, until
this test has run on the target machine and its table has been pasted here:

```text
tests/weights_usage_cost.rs
  cargo test --release --test weights_usage_cost -- --ignored --nocapture
```

The test loads one pinned checkpoint, runs a fixed 64-token greedy decode five
times in each mode, and prints a table:

| mode | tok/s (median) | p50 token ms | p95 token ms | output hash | event bytes |
|---|---:|---:|---:|---|---:|
| report off | measured | measured | measured | must equal baseline | 0 |
| counts, `sample_every = 32` | measured | measured | measured | must equal baseline | measured |
| counts, `sample_every = 1` | measured | measured | measured | must equal baseline | measured |
| counts + activations, `sample_every = 1` | measured | measured | measured | must equal baseline | measured |

It fails if any mode changes the token ids or the logits bits, not if a mode is
slower. The point of the first assertion is that observation must not perturb
generation; the point of the table is that the default interval is chosen from a
measurement. A separate GPU case times one synchronous readback with the same
harness and reports it in microseconds; it is ignored where no adapter exists.

## 5. `infer --activation-report <path>`

```bash
ferrisres infer --model-path <checkpoint> --config <preset> \
  --prompt "…" --activation-report /kaggle/working/evidence/weights-usage.jsonl
```

- One JSONL line per request, with the same fields as the event's `data` object,
  plus `ts` and `outcome`. `schema` is the same string as in the event.
- The file is opened before generation. If it cannot be opened, the command
  fails with `report_open_failed:<path>` before any token is produced. A run
  that was asked for a report never produces none silently.
- Each line is written and flushed at the end of the request. A write failure is
  a named error; the token output is already produced, so the command exits
  non-zero and says which line failed. It does not delete the file.
- The same sampling and cap rules apply. The CLI default is off; when the flag
  is present the default is `sample_every = 8`, `max_samples = 256`. There is no
  flag for a raw offset, a tensor name or an activation dump.
- Storage is **evidence, not weights**. On Kaggle it goes under
  `/kaggle/working/evidence/` and is uploaded as an evidence dataset, never as a
  model or checkpoint dataset. It is not placed beside a checkpoint, not listed
  in a model manifest, and never read by the loader. Deleting it changes no
  model output. Retention follows `docs/data-retention.md`.

## 6. The edit manifest (`ferrisres.edit.v1`)

An edit is a set of sparse element deltas against one exact base, written
offline into a **new** checkpoint. It is not an overlay applied at load and it
is not a request parameter.

```json
{
  "format": "ferrisres.edit.v1",
  "base_sha256": "9f2c…",
  "created_by": "operator@build-host",
  "created_at": "2026-12-12T14:03:00Z",
  "deltas": [
    {
      "tensor": "layers.3.moe.expert.1.down",
      "dtype": "f32",
      "element_offset": 4096,
      "element_count": 2048,
      "delta_file": "deltas/l3e1down-4096.f32",
      "sha256": "d1a7…"
    }
  ],
  "eval": {
    "suite": "edit-v1",
    "result": "pass",
    "artifact_sha256": "c5b0…",
    "cases": [
      {"id": "target_behaviour", "pass": true, "reason": "…"},
      {"id": "general_regression", "pass": true, "reason": "…"}
    ],
    "recorded_at": "2026-12-12T14:20:00Z"
  }
}
```

| field | rule |
|---|---|
| `format` | exactly `ferrisres.edit.v1` |
| `base_sha256` | 64 lowercase hex characters; SHA-256 of the whole base file |
| `created_by` | non-empty principal string; provenance, **not** authentication |
| `created_at` | optional RFC 3339 timestamp |
| `deltas` | 1 to 4096 entries; sorted and non-overlapping within one tensor |
| `tensor` | exact base tensor name; must exist in the base header |
| `dtype` | delta element type; `f32` in v1, little-endian. This is the delta's type, not the base's |
| `element_offset` | dequantised element offset, `u64`; checked arithmetic |
| `element_count` | positive; `element_offset + element_count <= tensor.numel` |
| `delta_file` | relative path, resolved against the manifest directory; no `..`, no absolute path, no escaping symlink |
| `sha256` | SHA-256 of the delta file bytes; file length must be exactly `element_count × 4` |
| `eval` | optional; if present, `suite`, `result`, `cases`, `artifact_sha256`, `recorded_at` |

`base_sha256` is the only base identity in the manifest. The base's byte length,
tensor shapes and quant types are not declared; they are resolved from the file
that matches the hash. A caller cannot declare a dtype to make a bad offset
pass.

### Verification refusals

`ferrisres edit verify --base <path> --manifest <path>` and `edit apply` refuse,
by name, before writing anything:

- `base_hash_mismatch` — the base's SHA-256 differs from `base_sha256`; the error
  prints both hashes.
- `unknown_tensor` — the tensor is absent from the base header.
- `out_of_bounds` — `element_offset + element_count` exceeds the tensor's
  element count, or the addition overflows.
- `non_finite_delta` — any value in the delta file is `NaN`, `+Inf` or `-Inf`.
- `dtype_mismatch` — the delta file is not the declared `f32`, or its length is
  not `element_count × 4`.
- `delta_hash_mismatch` / `delta_size_mismatch` — the delta file is not the one
  the manifest names.
- `overlapping_ranges` — two deltas in one tensor overlap.
- `unsupported_quantised_base` — `edit verify` on a quantised base whose range
  does not cover whole quant blocks. A partial block cannot be applied without
  changing untouched values (section 7).
- `unsupported_base_format` — `edit apply` writes safetensors only in v1. A GGUF
  base is refused rather than rewritten in place, because a partial block
  rewrite is not block-accurate (section 7).
- `path_escape` — an absolute delta path or one that leaves the manifest
  directory.
- `empty_edit` — no deltas.

`eval` is **not** verified by `edit apply`: it is a claim about the output, and
the output does not exist until the write finishes. With `--require-eval`,
`apply` requires the block to exist and `result == "pass"`, nothing more. A
human reads the cases; a manifest is evidence, not permission.

The writer:

1. opens the base read-only and checks the hash before reading a tensor;
2. writes `<out>.tmp`, `fsync`s, then renames to `<out>`; the base is never
   mutated;
3. prints the output SHA-256 and writes `<out>.provenance.json` with
   `base_sha256`, the manifest's own hash, `created_by`, and the output hash;
4. refuses to overwrite an existing output unless `--force` is explicit.

### Relationship to `ferrisres.overlay.v1`

| concept | `ferrisres.overlay.v1` (load time) | `ferrisres.edit.v1` (offline) |
|---|---|---|
| lifetime | applied in memory while serving | written to a new checkpoint |
| base | `base.sha256`, `base.bytes`, optional GGUF `base.tensors` | `base_sha256` only |
| delta range | `offset_elements`, `length` | `element_offset`, `element_count` |
| delta file | `file`, `sha256` | `delta_file`, `sha256` |
| dtype | delta `f32`/`f16`; base quant type declared per GGUF tensor | delta `f32`; base dtype resolved |
| evaluation | `eval` required; the `overlay-v1` gate runs before binding | `eval` optional; a reviewer reads it |
| quantised base | supported at load (`cpu_f32_delta`, `gpu_q8_replacement`) | refused by `edit apply` in v1 |

The field mapping is mechanical (`offset_elements → element_offset`,
`length → element_count`, `file → delta_file`, `base.sha256 → base_sha256`), so
the verifier should be shared rather than written twice. If the overlay branch
lands first, `edit` reuses its base-bound checks; if not, `edit` owns the checks
listed above. An edit manifest without `eval` is a valid edit manifest but is not
convertible to an overlay manifest, because the overlay manifest requires the
gate block.

### Why editing is offline

- A request is untrusted input. Letting it name a tensor and an offset would let
  it flip a safety-relevant weight, bypass every gate, and make the response
  unreproducible.
- The model handle is shared by concurrent sessions. An in-request mutation
  would be visible to every other session unless the whole model is
  copy-on-write, which no serving path does.
- An edit must be evaluated on the **merged, re-quantised artefact**, not on the
  delta or on a sidecar. That requires writing a file and running the gate
  (`docs/self-editing.md`).
- The model may propose an edit. It may never decide that the edit is
  acceptable. `created_by` records the human or service that ran the offline
  step; the proposal is data.

`serve` has no edit route and no edit field. `/native/v1` has no edit field. A
request that sends one is rejected with `unsupported_feature`, naming the field;
it is never ignored. The only path from a manifest to a served model is a new
file, a new hash, and a separate `serve --model-path`.

## 7. Hazards

### Raw offsets in a request

A request that can name `tensor` and `element_offset` is a remote write
primitive with no evaluation, no review and no rollback. It also binds the
caller to one checkpoint's layout, so the same request silently means something
else after a re-quantisation. The server therefore has no such field, and an
unknown field is an error rather than a no-op. The offset-bearing input is an
offline manifest, on the operator's disk, with a base hash and a delta hash.

### Editing a layer whose removal changes behaviour

Usage answers "was this read", not "does this matter". Ablate the target on a
fixed probe set before editing:

- If zeroing the layer or tensor changes the behaviour under test, the edit is
  **behaviour-changing**. It must be evaluated on the merged artefact with the
  full suite and a general-regression case, and the manifest must say so.
- If zeroing it changes nothing, the edit is likely decoration: the report has
  found a weight the workload reads but does not depend on. Record that result;
  do not present the edit as an improvement.
- Run the same budget on randomly chosen layers as a control. If targeted and
  random edits score the same, the targeting is not evidence
  (`docs/self-editing.md`).

A hot expert is not automatically a good target, and a cold one is not
automatically safe: a cold expert may be the only path for a rare behaviour the
evaluation set contains.

### Quantised weights: the offset is in dequantised elements

`element_offset` indexes the tensor after dequantisation. It is never a byte
offset into the packed block stream. A `Q4_K` block is 144 bytes for 256
elements; `Q8_0` is 34 bytes for 32. Writing four bytes at `offset × 4` would
land inside a scale or a packed nibble and corrupt 32 or 256 values.

Consequences for an editor:

- A block that intersects the range must be dequantised, edited and requantised
  as a whole. A range that covers part of a block is not representable by an
  in-place byte patch.
- Requantising a block changes **every** value in that block, including values
  outside the declared range. The output is therefore not "base plus delta" at
  bit level, even though it is at value level before rounding. The provenance
  must record the base quant type and the fact that touched blocks were
  requantised.
- `edit apply` refuses a quantised base in v1 rather than pretend. The
  supported quantised mechanism is the load-time overlay: `cpu_f32_delta`
  dequantises the edited tensor to an owned f32 replacement, and
  `gpu_q8_replacement` requantises that f32 result to `Q8_0` (lossy by design).
  Both record the replacement type and tensor hash.
- On the GPU-resident path the weights are raw GGUF bytes and there is no f32
  copy. An edit must happen before upload, not by poking a device buffer.

### No silent fallback

Every one of these is a named outcome, never a zero, an empty array or a
successful-looking default:

| situation | required behaviour |
|---|---|
| reporting policy is off and the client did not ask | no event; no empty event |
| client asked, policy is off | `unsupported_feature`, reason `weights_usage_disabled` |
| a layer is dense, not MoE | `"moe": null`; not zero counts |
| the GPU path has no MoE | `unavailable: [{field:"layers", reason:"gpu_resident_has_no_moe"}]` |
| prefill is not collected | `coverage` omits `prefill_exact`; `unavailable` says why |
| the sample cap is reached | `window.truncated: true`; counts stay partial; no extrapolation |
| an expert was selected with a zero weight and skipped | it is counted as selected; the distinction is documented, not hidden |
| the event exceeds its byte cap | keep the busiest layers; `unavailable: [{field:"layers", reason:"event_cap"}]`; `truncated: true` |
| the report sink fails | `report: "failed"`; generation still completes; the operator sees the failure |
| `infer` cannot open the report file | fail before generation with `report_open_failed` |
| a LoRA is merged in memory | `merge: "merged"`; `served_weights_sha256` is `null` with a reason; never imply the checkpoint hash describes the served weights |
| the base changes between hash and read | `base_changed_during_read`; refuse |
| an unsupported quant type is met | refuse by name; never zero-fill (the GGUF and quant-GPU paths already do this) |
| `eval` is absent | `eval: null`; `apply` says `unevaluated: true`; `--require-eval` refuses |

### The checkpoint hash is not the served model when LoRA is merged

`CpuBlockAttnResModel::merge_lora` dequantises ternary weights to f32, adds the
LoRA delta, requantises to ternary, and drops the adapter manager. After that,
`model_sha256` names the file that was loaded, not the weights that are serving.
The event must list the adapter file hashes and `merge: "merged"`, and must not
claim a served-weights hash it does not have. A true `served_weights_sha256`
would require hashing every in-memory tensor or the merged artefact; that is not
implemented. Until it is, an edit review treats a merged run as
**not fully attributable**.

### Prompt hashes are guessable

A hash is not anonymisation. For a short prompt, an attacker can enumerate
candidates and confirm a match. If the prompt is sensitive, do not enable the
report, or key the hash with a host-held secret and record the key id so the
report is attributable only on that host. The unkeyed form is the default
because it is reproducible across hosts.

## 8. Acceptance tests

These are the tests the implementation must land. They fail on the current
branch because the features do not exist; they are the contract for the change.

| # | test | setup | assertion |
|---|---|---|---|
| 1 | `weights_report_disabled_is_byte_identical` | fixed checkpoint, fixed prompt, greedy decode, seed fixed; run with the report off, then with it on to a file | generated token ids are equal; teacher-forced logits are equal bit-for-bit; the report file does not exist in the off run; enabling the report writes exactly one line |
| 2 | `expert_counts_match_router_top_k` | a `CpuMoELayer` with deterministic pseudo-random router weights; fixed input; `top_k` in `1..=num_experts + 1`; ties and both `renormalize_topk` values | the event's `expert_ids`/`expert_counts` equal the tally of `selected_experts` from `top_k_select_with_probs`, ignoring the slots the selector clamps when `top_k > num_experts`; `sum(counts) == observations × min(top_k, num_experts)`; no expert weights, logits or activations appear in the event |
| 3 | `edit_manifest_wrong_base_hash_is_refused` | one valid base and manifest; change one nibble of `base_sha256`; also test a different file of the same length | `edit verify` and `edit apply` return `base_hash_mismatch`, print both hashes, exit non-zero, and create no output file |
| 4 | `request_cannot_name_an_offset` | POST `/native/v1/respond` with `weights: {tensor, element_offset, element_count, delta}` | the request is rejected with `unsupported_feature` naming `weights`; the model hash is unchanged before and after; the next request's output is unchanged; `ferrisres infer --offset` is not a flag |
| 5 | `edit_manifest_rejects_bad_ranges_and_values` | table: offset + count past `numel`, `u64` overflow, unknown tensor, overlapping deltas, delta length ≠ `count × 4`, wrong delta hash, `NaN`, `+Inf`, `-Inf`, absolute delta path, empty delta list | each case returns its named refusal and writes no output |
| 6 | `activation_report_is_one_line_per_request` | two requests with different prompts | exactly two lines; both parse as `ferrisres.weights.used.v1`; the key set is the allowlist above; no line contains the prompt text or any token text; `window.decode_sampled <= max_samples`; `truncated` is set when the cap binds |
| 7 | `report_write_failure_is_named` | an unwritable directory | `infer` exits non-zero with `report_open_failed` before generation; `serve` emits `report: "failed"` once and still returns the completion |
| 8 | `merged_lora_is_not_reported_as_the_checkpoint` | a model with a merged adapter | `adapters[].merge == "merged"`; `served_weights_sha256` is null with a reason; the event does not claim the checkpoint hash describes the served weights |

Test 2 must use the selector in `src/model/cpu_moe.rs`, not a second
implementation of top-k. A reimplementation would agree with itself and prove
nothing. Test 3 must not rely on a hash collision; it must change the file or
the manifest.

## 9. Non-goals

- **Attention kernels.** This contract does not change RoPE, full or
  hybrid/linear attention, block-attention or GQA arithmetic, and does not
  report per-head attention matrices.
- **Tokenisation.** The prompt hash is over rendered bytes; the tokenizer hash
  names the artefact. No token-id stream is added to the report.
- **Per-token dumps.** `weights.used` is one terminal event per request. There
  is no per-token event, no per-layer event and no activation vector in the
  default report. A per-token activation dump is a debug build, not this
  contract.
- **Remote telemetry.** Nothing is sent to a remote collector. The report is a
  local file or a Kaggle evidence dataset; the engine never posts it.
- **A causal explanation.** The report is a ledger of reads, not an attribution
  method. It is not gradients, Shapley values or a claim that an expert caused
  an output.
- **In-session adaptation.** The only state that adapts within a session is the
  delta-rule state in the hybrid linear-attention layers; it is ephemeral and
  is not a weight edit (`docs/self-editing.md`).
- **A general checkpoint writer.** `edit apply` writes safetensors, and only
  after the checks above. GGUF rewriting, packed re-quantisation and GPU-buffer
  editing are out of scope for v1.

## Appendix: what the current code can and cannot support

This appendix records the code facts the contract relies on. It is not a plan.

Supported by existing structures:

- `CpuMoELayer::top_k_select_with_probs` already returns `selected_experts`,
  `expert_weights` and `gate_probs` for every token
  (`src/model/cpu_moe.rs`).
- `CpuTokenGenerator::decode_layer_forward` calls `moe.forward`, which calls
  `forward_with_routing(..., None, 0, None)`; the selections are computed and
  discarded. A counts sink can be added at that call without changing the
  arithmetic.
- `forward_prefill` computes `selected_experts` and discards them; a tally is a
  counters-only change. Do not route prefill through the serial
  `forward_with_routing` path just to report: its own comment says LoRA and
  routing collection need the per-token path.
- `visits`, `kv_sharing` and `local_window` are on `CpuBlockAttnResModel`, and
  `attention` is an `AttentionPattern` whose `kind(layer)` returns `Full` or
  `Linear`; `block_config.boundary_layers` gives the block boundaries. The
  attention block is therefore derivable without inspecting a kernel.
- `sha256_file` exists in `src/cluster/mod.rs` and
  `src/training/validation.rs`; it is not wired into the inference loader, and
  there is no digest cache keyed by file identity.
- `GgufFile` exposes each tensor's name, shape, GGML type and element count;
  `load_tensor` already refuses an unknown name and dequantises by type.
- `LoraSidecar` is reversible and does not rewrite base bytes, so its adapter
  hash is reportable without changing the base identity.

Not supported today:

- `/native/v1` is design only (`docs/design/native-inference-protocol.md`); no
  route serves it.
- Neither `CpuTokenGenerator` nor the server has a report sink, a request id, a
  prompt hash or a checkpoint hash.
- Cached decode refuses `AttentionPattern::Hybrid3To1` by name, so a served
  event is full-attention today. The `attention` block is the model's pattern,
  not a promise that a hybrid path serves.
- The serving decode path stores no activations. `LayerActivations` is populated
  by the training backward path (`src/training/backward.rs`), where an
  expert-token costs 153,600 bytes at the 111M shape.
- The GPU-resident path has no MoE (`supports_full` excludes it) and no per-layer
  readbacks. Expert usage there is `unavailable`, not zero.
- `merge_lora` changes the in-memory ternary weights and drops the manager.
  There is no post-merge hash, no merged-artefact manifest, and no way to
  reconstruct the served weights from `model_sha256` alone.
- `--lora-path` is a CLI-level weight mutation that never passes through an edit
  manifest. It is offline relative to a request, but it is not covered by
  `ferrisres.edit.v1`; a run that uses it cannot claim full weight attribution.
- `CpuGenerateConfig` has no report, sample-interval or cap fields.
- The `ferrisres edit` subcommand and the `ferrisres.overlay.v1`
  implementation are not on this branch; `docs/overlay.md` is on
  `feat/overlay-gate` (commit `1de9b82`). The edit verifier can share the
  overlay checks once that lands.
- No prompt-hash helper exists in the inference path. The corpus hash in
  `src/corpus/generate.rs` hashes shape, system and user for deduplication; it is
  a different contract and must not be reused.
