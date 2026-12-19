# Tokenizer

Status: **training, inspection, fertility and fail-closed validation exist.**
`tokenizer train` builds the byte-level BPE with the fixed special block;
`tokenizer inspect`, `tokenizer fertility` and `tokenizer validate` exist in the
CLI. A 32,768-token artefact trained on a small licence-clean sample is
committed at `artifacts/frs-tokenizer-32k/0.1.0/` (experimental sample, not the
full weighted production mix). `train` still defaults to the 259-token byte
tokenizer unless `--tokenizer` is passed. This fixes the design, the corpus,
the gates, and the distillation problem it creates.

## Why a 32k tokenizer, and why not 151k

The head is `hidden × vocab` parameters and the embedding is `vocab × hidden`.
At 151k and hidden 768 the head alone is ~116M parameters — the whole Small
budget — and the embedding another 116M. The tokenizer is not a detail; it is
the largest single tensor in a small model.

| vocab | head + embedding at hidden 768 | share of a 111M model |
|---:|---:|---:|
| 32,768 | ~50M | ~45% |
| 151,936 | ~233M | >100% (impossible without tying and a smaller hidden) |

So Nano and Small use **32,768**; Base and Large may keep 151k for teacher
compatibility and capacity. The two vocabularies are separate artefacts with
separate major versions.

## The design

| choice | decision | reason |
|---|---|---|
| algorithm | **BPE** with byte fallback | deterministic, fast, the `tokenizers` crate trains it in Rust; no Python in the pipeline |
| vocab | **32,768** tokens: 256 byte tokens + merges + specials | one size for Nano and Small so the corpus is shared |
| unknown token | none | byte fallback makes every input representable |
| normalisation | **none** (no NFC, no lowercasing) | Rust, Nix and Python are whitespace- and case-sensitive; normalising changes source |
| pre-tokeniser | byte-level, whitespace-preserving | indentation must survive a round trip |
| pre-tokeniser, code mode | `--pre-tokenizer code`: a Llama-3/StarCoder-style `Split` regex sequence, then the byte-level mapping | Rust operators and JSON punctuation stay whole; the default is unchanged |
| specials | a fixed block, see below | chat and tools need stable ids |
| tying | embeddings tied for Nano/Small | the head must not be the model |

### Special tokens

```
<pad> <bos> <eos>
<system> </system> <user> </user> <assistant> </assistant>
<tool> </tool> <tool_call> </tool_call> <tool_result> </tool_result>
<fim_prefix> <fim_suffix> <fim_middle>
<plan> </plan> <step> </step> <reasoning> </reasoning>
<delegate> </delegate> <done> <pause>
<quarantine> </quarantine> <withhold>
<concept> </concept>
```

The order above is the order the tokens are added to the vocabulary; ids are
assigned in that order, so changing it is a tokenizer major version.

The chat template is rendered by **one** function, versioned with the tokenizer,
shared by the dataset builder and the runtime. A stop-token set accompanies it.
Reserve a small id range for future roles; do not let a fine-tune allocate
specials ad hoc.

### Stop-token set

| stop sequence | purpose |
|---|---|
| `<done>` | end of an agentic loop step (run loop termination) |
| `<eos>` | end of an assistant turn |
| `</tool_call>` | end of an LFM-style tool-call span |
| `<tool_call>` | start marker used to delimit tool-call JSON |

The default stop set for inference (`--stop-sequences`) is `<done>`;
tool-use inference appends `</tool_call>` to stop after the first call.

## Training the tokenizer

The corpus is sampled from the same licence-clean sources as the model corpus
(`source-index.md`), with these weights:

| share | content |
|---:|---|
| 35% | Rust and Nix source, tests and docs |
| 20% | English prose and technical text |
| 15% | German prose |
| 10% | tool schemas, JSON, CLI help and error strings |
| 10% | chat and instruction text, with the role markers |
| 10% | public-domain long text |

Rules: deduplicate, scan for secrets, sort files by path and hash before
sampling so the build is reproducible, and record the exact sample manifest
(paths + sha256) with the tokenizer. A tokenizer trained on a different sample
is a different artefact.

Build it with the `tokenizers` crate in a `ferrisres tokenizer train` command;
no Python, no notebooks in the build path.

### Bilingual EN/DE + Rust/JSON mix

For a bilingual model that also writes Rust and JSON, train on:

| share | content |
|---:|---|
| 40% | English prose |
| 30% | German prose |
| 20% | Rust source, tests and docs |
| 10% | JSON (tool schemas, configs, API payloads) |

Use `--pre-tokenizer code` for this mix. It replaces the GPT-2 byte-level
regex with a Llama-3/StarCoder-style regex: contractions, letters with an
optional leading space, numbers of up to three digits, punctuation clusters
with an optional leading space, and whitespace runs ending at newlines. The
byte-level mapping is still applied after the split and the byte-level decoder
is kept, so encode/decode stays lossless. Two companion flags tune it:

- `--digits-split` splits numbers into single digits (`\p{N}` instead of
  `\p{N}{1,3}`), so arithmetic and JSON numbers stay consistent.
- `--indent-tokens` registers `"  "`, `"    "`, `"        "` and
  `"            "` as non-special added tokens, so a 2-space indentation level
  is a single token.

The defaults are unchanged: without flags, training uses the GPT-2 byte-level
pre-tokenizer and produces the same `tokenizer.json` as before. The committed
32k artefact is unchanged.

For a bilingual + code model trained from scratch, **64k–100k** is the
recommended vocabulary size: German compounds and code identifiers both pay a
large tax at 32k, and the byte fallback keeps the vocabulary safe on thin
corpora. The 32k artefact stays the shipped Nano/Small tokenizer until a new
artefact is trained, hashed and versioned.

## Gates

| gate | pass |
|---|---|
| round trip, random bytes and UTF-8 | `decode(encode(x)) == x` for every case |
| indentation | tabs and spaces survive exactly, including trailing whitespace in a string literal |
| no unknown token | zero `<unk>` on the eval mix |
| fertility, per language | report tokens/byte on English, German, Rust, Nix, JSON; compare to the teacher's 151k tokenizer on the **same text** |
| fertility target | within 1.25× the 151k token count on English/Rust/Nix; report German separately (a 32k vocab pays more there) |
| tool calls | a rendered tool call and its result tokenise deterministically, and the stop tokens end the turn |
| FIM | prefix/suffix/middle round-trip on Rust and Nix; the model can infill |
| determinism | two builds from the same manifest produce the same `tokenizer.json` hash |
| frozen | `tokenizer_sha256` recorded in the model config and the checkpoint |

A tokenizer that fails round-trip is unshippable regardless of fertility.

## The distillation problem, stated plainly

The teacher is Qwen3 at **151k**; the shipping Small is **32k**. Distillation as
implemented copies teacher logits into a student of the same vocabulary. With
different vocabularies, the token positions do not correspond, so there are
three honest options:

1. **Match the teacher for the first student.** Train the 111M shape with a 151k
   vocab for the pipeline and the gradient work. It is not the shipping Small —
   the head dominates — but it proves distillation end to end.
2. **Align on text, not token ids.** Use byte offsets to find positions where a
   teacher boundary equals a student boundary, project the teacher's top-k through
   a byte-equality table, and train with hard CE plus a soft KL on the aligned
   positions only. Specified in `text-aligned-kd.md`; the spans must be exact and
   the dropped mass reported.
3. **Skip logit distillation for the small tier.** Use SFT and preference
   training on rendered text, and keep distillation for Base.

Recommendation: **1 first, 2 for the shipping Small, 3 as the fallback.** Do not
quietly pretend the vocabularies match; a logit tensor copied across vocabularies
is the same class of bug as the 4.89 gradient.


## CLI

```
ferrisres tokenizer train --corpus <dir-or-file> --vocab 32768 --out <dir> [--licence-map licences.json] [--pre-tokenizer byte-level|code] [--digits-split] [--indent-tokens]
ferrisres tokenizer inspect --tokenizer <tokenizer.json>
ferrisres tokenizer fertility --tokenizer <tokenizer.json> --text <file>
ferrisres tokenizer validate --tokenizer <tokenizer.json> --checkpoint <prefix|.safetensors|.json>
ferrisres tokenizer validate --tokenizer <tokenizer.json> --config <config.json>
```

`tokenizer validate` is fail-closed and checks the tokenizer against the model
config (or the sibling JSON of a native checkpoint):

- tokenizer `vocab_size` equals config `vocab_size`, and the native
  checkpoint's `embed_tokens` row count when weights are present;
- `tokenizer_sha256`, when recorded in the config, equals the SHA-256 of the
  tokenizer bytes;
- every token in [`SPECIAL_TOKENS`] exists at its canonical id, optional config
  `special_tokens` entries agree, and special ids are unique;
- deterministic sample text (every ASCII code point, Latin-1/UTF-8 text,
  indentation, tabs and trailing spaces, plus optional `--sample <file>`)
  round-trips through encode/decode;
- no encoded id is outside the vocabulary or equal to a `<unk>` id.

Mismatches exit non-zero with a named error and no fallback:
`tokenizer_vocab_mismatch`, `tokenizer_checkpoint_vocab_mismatch`,
`tokenizer_sha256_mismatch`, `tokenizer_special_missing`,
`tokenizer_special_id_mismatch`, `tokenizer_special_id_duplicate`,
`tokenizer_unknown_token`, `tokenizer_roundtrip_mismatch`,
`tokenizer_config_missing_vocab_size`, `tokenizer_sample_invalid_utf8`.

### Pairing a tokenizer with a checkpoint

`tokenizer train` writes `tokenizer.json`, `special_tokens.json`,
`sample-manifest.jsonl` and `SHA256SUMS`; `sample-manifest.jsonl` records each
training file's relative path, SHA-256, byte size and licence. The sampler is
deterministic (paths sorted before hashing/training), so two runs on the same
input and `--vocab` produce the same `tokenizer.json` hash.

To pair the artefact with a native checkpoint config, record these fields in
its JSON (already present in `BlockMoeResConfig` with serde defaults so old
checkpoints still load). For GGUF, `ferrisres export --format gguf --tokenizer
<tokenizer.json|artefact-dir>` validates the vocabulary and records
`tokenizer.ferrisres.{name,version,sha256,vocab_size}` plus
`tokenizer.ggml.model = "gpt2"`:

```json
{
  "vocab_size": 32768,
  "tokenizer": "frs-tokenizer-32k",
  "tokenizer_version": "0.1.0",
  "tokenizer_sha256": "98aa17a1e7d02e033647dd171d26a73872a2ae49b341bb39d1ce5387963feaf8",
  "special_tokens": { "<pad>": 0, "<bos>": 1, "<eos>": 2 }
}
```

For the committed experimental 32k artefact the `tokenizer_sha256` is
`98aa17a1e7d02e033647dd171d26a73872a2ae49b341bb39d1ce5387963feaf8`. Run
`ferrisres tokenizer validate` after changing either side; `ferrisres evaluate`
runs the same validation before scoring any held-out token (see
`eval-foundation.md`). The committed artefact was trained on a small 5,684-file
(~24 MB) licence-clean sample, not the production weighted mix below; it is a
deterministic build proof, and changing the sample or vocabulary is a new
tokenizer version.

## Artefacts

```
frs-tokenizer-32k/0.1.0/
  tokenizer.json
  chat-template.jinja
  special_tokens.json
  sample-manifest.jsonl      paths + sha256 + licence
  SHA256SUMS
```

The tokenizer is versioned independently of the model. A tokenizer change is a
**major** model version (`naming.md`), because the id mapping no longer applies.

## What the model config records

```json
{
  "tokenizer": "frs-tokenizer-32k",
  "tokenizer_version": "0.1.0",
  "tokenizer_sha256": "…",
  "vocab_size": 32768,
  "chat_template": "chat-template.jinja@sha256:…"
}
```

`train` must refuse a checkpoint whose tokenizer hash does not match the data it
is given; resuming with a different tokenizer is a named error, not a surprise.

## What is not decided here

- Whether the bilingual+code tier moves past 32k; the recommendation above is
  64k–100k, measure fertility first.
- Whether the agentic `<delegate>` pair needs a sub-agent addressing convention
  (`<delegate>name(args)`); this is an agent-runtime decision, not a tokenizer one.
- Whether the code tokenizer should include repository-structure markers
  (`<file>`, `<path>`); this is a corpus-format decision, not a tokenizer one.
