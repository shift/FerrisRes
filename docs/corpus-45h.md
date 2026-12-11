# Corpus for the 45-hour run

Status: **budget and plan, 2026-12-11.** No new data has been fetched.

## What the 45 h run can consume

Planning rate: **~250 tok/s** after checkpoint, validation and upload overhead
(the compute rate is 324 tok/s; the host-sync attempt that targeted the gap was
measured and rejected).

| wall clock | tokens |
|---:|---:|
| 11 h session | ~10M |
| 45 h (4 sessions) | **~40M** |
| 45 h, if the two-rank pre-flight scales 1.8–2× | ~70–80M |

## What exists

- `sectionme/ferrisres-pile-60k`: `corpus.txt`, 327,696,043 bytes.
- At the measured 0.25 tok/byte for a Pile mix, that is **~82M tokens** before
  the agentic slice.
- `scripts/agentic_corpus/generate.py` adds the agentic text; the kernel mixes
  it at `AGENTIC_FRACTION=0.04`.
- The mixed shard is built with `frs-tokenizer-32k` 0.2.0
  (sha `1e92eeeb…3e4424`); any other tokenizer is refused.

Consequence: a **single-epoch ~40M-token run fits the corpus**. An 80M-token run
would pass over the stream roughly twice, which is acceptable but must be stated
as repeated data, not as fresh tokens.

## The val split

`mix_and_pack.py` carves `VAL_TOKENS` (default 2M) from the **end** of the
general stream and places the agentic val first, so the fixed first-N val
windows contain both sources. It is deterministic and disjoint from train. The
kernel refuses byte-identical train/val shards. `eval-native` scores the first
`--windows` windows from the shard start, so the same windows are evaluated
every time.

## Todo before a 100M+ token campaign

1. **More licensed data.** 82M tokens cannot supply a 100M+ single-epoch run.
   Add sources to the plan with a licence and revision, not by repeating the
   same file under a new name.
2. **Pre-pack once.** The 45h kernel re-tokenizes 327 MB at the start of every
   session (~20–40 min each, ~1.5–2.5 h of the 45 h). Build `frs-s-mixed` once
   in a CPU session, upload it as a private dataset, and let the kernel reuse
   `shards/train-00000.bin` and `shards/val-00000.bin` when present. Not done
   yet because it is an invasive change to a kernel that must work tomorrow.
3. **British English.** Do not mechanically rewrite American spellings. Weight
   British-English sources in the plan and record that weight in the manifest,
   so the tokenizer and the model see British forms. The persona prompt alone
   does not train adherence.
4. **Held-out honesty.** Keep a held-out split that was never trained on; the
   current val is carved from the training stream's tail, which is fine for a
   training curve but is not a clean benchmark.
