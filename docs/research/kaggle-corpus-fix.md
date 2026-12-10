# Kaggle corpus secret-scan fix — record, 2026-12-10

Status: **measurement and implementation, 2026-12-10.** Branch
`fix/corpus-secret-granularity`, based on `e1e6336`. `[M]` marks a number
measured in this work; `[U]` marks something not yet verified.

## 1. Root cause `[M]`

`src/corpus/build.rs` treated every non-`.jsonl` source file as **one**
document, then ran `secret::scan` on the whole file. A single hit dropped the
entire file with `drop_reasons["secret"] += 1`.

The Kaggle kernel `sectionme/ferrisres-frs-s-pretrain-pile60k` failed on
`corpus.txt` (327,696,043 bytes) with the manifest
`files_seen=1, documents=0, bytes=0, tokens=0`. An independent scan of the same
file found 70 secret-shaped strings (39 AWS access keys, 4 private keys,
6 Google API keys, 5 generic API keys, 15 URLs with credentials, 1 bearer
token), so the whole-file drop was inevitable. The pre-fix builder was not
re-run; the failure log and the pattern counts are the evidence.

## 2. Real 327 MB scan `[M]`

After the fix, at seq_len 4096 with the 0.2.0 tokenizer:

| metric | value |
|---|---:|
| tokens | 92,409,856 |
| documents | 5,090 |
| secret findings | 70 |
| secret chunks dropped | 47 |
| bytes kept / raw | 324,638,490 / 327,696,043 |
| tokens per byte | 0.2820 |
| document drop rate | 0.915 % (47 / 5,137) |

## 3. Fix `[M]`

- Raw text is split into independent documents of at most 64 KiB, grouped at
  blank-line paragraph boundaries. An over-long paragraph is cut at a UTF-8
  lead byte.
- Each chunk is UTF-8 validated, secret-scanned, deduped and tokenised on its
  own. One secret or invalid byte drops only its chunk.
- JSONL stays one document per file.
- `secret_scan.files_dropped` is now `documents_dropped` (serde alias kept for
  old manifests); `stats.json` reports `secret_documents_dropped`.

Tests added: secret in one chunk among clean chunks, secret-only input,
invalid UTF-8 in one chunk, empty/whitespace chunks, and UTF-8-bounded chunk
sizing. Full `cargo test --lib` passed 1,885 tests; the corpus integration
tests passed 6 + 8.

## 4. Kaggle CPU data stage `[M]`

Kernel `sectionme/ferrisres-corpus-fix-cpu-data-stage` completed on commit
`e14c018` (before the rebase onto `e1e6336`). Build 438 s, data 314 s. It
produced the same numbers as local: **92,409,856 tokens, 5,090 documents,
47 secret chunks dropped, 70 findings, 0.281999 tok/byte**. No GPU was used;
this is a data result, not a training result.

## 5. Kaggle GPU smoke `[M]`

Kernel `sectionme/ferrisres-corpus-fix-gpu-smoke` version 2 completed on a
**Tesla T4** (Vulkan, adapter index 0) at commit `e14c018`. Tokenizer 0.2.0
sha256 and the GPU/CPU parity gate passed before training.

Two arms, identical data, model, seed 42, batch 1, seq_len 1024, 20 steps
(20,480 tokens each), MTP 0.5, RiRoPE block 8:

| arm | first → last loss | min | max step jump | tokens/s | peak RSS | peak GPU | rc |
|---|---|---:|---:|---:|---:|---:|---:|
| `1e-4` | 10.5633 → 9.7505 | 9.7505 | 0.3383 | 363.8 | 2,316 MiB | 8,463 MiB | 0 |
| `3e-3` | 10.5633 → 7.9398 | 6.7244 | 1.4109 | 317.6 | 2,796 MiB | 8,463 MiB | 0 |

The 3e-3 arm did **not** blow up or diverge in 20 steps. It descended faster
but oscillated more: step 7 rose 8.607 → 10.018, then fell again. Both arms
stayed alive with no device-error lines.

## 6. Measured blocker `[M]` / `[E]`

Kernel version 1 of the GPU smoke ran at the production `seq_len 4096` and
failed with `wgpu error: Out of Memory` before step 1 in both arms `[M]`.
This is consistent with `4096 × 32768 × 4 = 512 MiB` for the f32 logits buffer
against the 256 MiB default `max_buffer_size` `[E]`: the OOM is measured, the
exact limit is inferred. Version 2 at seq_len 1024 passed. **The 5.5 h
production run at seq_len 4096 is therefore not yet runnable on this T4.**

## 7. What remains `[U]`

- Fix or bypass the seq_len 4096 OOM (raise buffer limits or reduce memory).
- Run `mix_and_pack.py` and the agentic slice through the fixed builder.
- Verify checkpoint export and resume.
- Run and verify the long production training run.

The smoke used the general corpus only and is not evidence for long-run
behaviour. No 5.5 h run was started.
