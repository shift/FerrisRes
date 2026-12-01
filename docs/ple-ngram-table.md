# PLE n-gram table: sizing rule before implementation

Decision **A2** in [`architecture-adoption.md`](architecture-adoption.md) adopts a
lookup table keyed on recent tokens, injected through the PLE path that already
exists. This file fixes the one number that decides whether it is a feature or a
memory leak.

The rule, in one line: **the table is sized by design, not by the corpus.**
Anything else grows with data and turns a fixed model into an unbounded
dependency.

## Why the rule exists

A frontier model using this pattern was reported with 16 rows of 128 dimensions
looked up per token:

```
16 × 128 × 2 bytes (BF16) = 4 KiB per entry
```

Entries are n-grams, so the natural (wrong) size is the number of **distinct
n-grams in the training corpus** — a property of the data, not of the model:

| distinct 3-grams | table at BF16 |
|---:|---:|
| 1 M | 4 GiB |
| 4 M | 16 GiB |
| 10 M | 40 GiB |

Our corpus is 208 M tokens; distinct 3-grams plausibly run to tens of millions,
so an uncapped table would be **tens of GiB** — larger than every model we plan
to train, and it would appear in the checkpoint, the shard, and the memory
budget without ever being mentioned in a parameter count.

That is why the served recipe for such a model has an offload flag: the table
does not fit beside the weights.

## The rule

1. **Fixed slot count, hashed keys.** The table has `capacity` slots chosen at
   design time. A key is hashed to a slot; collisions overwrite (or are counted
   and dropped). Memory is `capacity × rows × dim × bytes`, known before training
   starts and printed in the run summary.
2. **Capacity is a config value with a stated default**, not derived from corpus
   size. Default sized so the table is a small fraction of the model: at 111 M
   and int8 with 8 rows × 64 dims (512 B/entry), **1 M slots ≈ 512 MiB** — that
   is already 2.4× the ternary weights, so the default should be smaller, e.g.
   262,144 slots ≈ 128 MiB, and the report must say so.
3. **Collisions are measured, not hidden.** Record the fraction of lookups that
   hit a slot holding a different key. If it exceeds a threshold, the table is
   too small and the run should say so rather than silently degrade.
4. **The table is a separate artefact** in the checkpoint, named and sized, so a
   resume and an export both carry it explicitly. A model file whose size changes
   with the corpus is a supply-chain problem, not a tuning choice.
5. **Not a substitute for parameters.** The table adds capacity for repeated
   surfaces (tool names, paths, protocol shapes). It cannot learn a rule. Any
   claim that it improves reasoning is a claim about memorisation.

## Integration with what exists

The model already has `ple_input_gate`, `ple_projection`, `ple_post_norm` and
`hidden_size_per_layer_input`, fed today by a pre-computed slice. The table is a
**producer** for that slice:

- key: the last `n` token ids (`ngram_size`, default 3), hashed;
- value: `rows × dim` rows of int8 (or f16), dequantised to f32 for the gate;
- injected at the configured layer ids (default one layer, not all).

No change to the transformer block, and no extra FLOPs per token: a lookup plus
a small matmul that the gate already performs.

## Acceptance tests

1. `table_memory_is_capacity_times_row_bytes` — measured allocation equals the
   configured arithmetic, not "about right".
2. `flops_per_token_are_unchanged` — step time at the same shape, table on
   versus off, within noise; the table must not add a matmul per token.
3. `collisions_are_counted_and_reported` — a deliberately undersized table
   reports a collision fraction over the threshold instead of silently
   degenerating.
4. `the_table_round_trips_through_a_checkpoint` — save, load, resume, same
   lookups; and the checkpoint's declared size matches the file.
5. `loss_improves_at_equal_tokens_on_repeated_surfaces` — measured on a corpus
   region with genuine repetition, with the table capacity printed beside the
   number. A gain that disappears when the table is sized to the eval set is a
   leak, not a result.

## What would make this false

If the measured gain comes only from sequences that appear in training, the
table is a memoriser for the eval, not a capability. Test 5 exists for that
reason, and it must be run on held-out data — which the corpus now has, after
the split was verified during the 2.048 M-token investigation.
