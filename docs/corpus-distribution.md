# Parameter–data distribution

Status: **audit of the written targets, 2026-11-26.** Every number is a **target**,
not a measurement: no source has been fetched, and the corpus builder v1 only
packs local files. The audit's point is the shape, and two mismatches it exposes.

## The tiers

| tier | params | vocab | context | role |
|---|---:|---:|---:|---|
| Nano | 46M | 32k | 8k | router, tool selector, Armor, embeddings, draft |
| Small | 111M | 32k | 8k | first shipping assistant |
| Base | 598M | 151k | 8k | quality tier |
| Large | 1013M | 151k | 8k | capacity at the same decode speed |

## The data subjects, as written

| subject | tokens | share | phase |
|---|---:|---:|---|
| General language (EN + DE) | 770M | 49.4% | pretrain |
| Code (general, Rust, crates, rust-lang, Nix, own) | 300M | 19.2% | pretrain |
| SFT (chat, German, authored) | 140M | 9.0% | SFT |
| Tools + traces + souls + child + math + long context | 235M | 15.1% | SFT / tool training |
| Documentation + doc-QA | 19M | 1.2% | grounding |
| Long-running (compaction, handoff, recovery) | 20M | 1.3% | SFT |
| Self-generated harness data | 27M | 1.7% | SFT |
| Safety / Armor | 9M | 0.6% | specialist + SFT |
| Secure development | 9M | 0.6% | SFT |
| Design patterns | 9M | 0.6% | SFT |
| Theory cards | 10M | 0.6% | SFT |
| Learning / child tutor | 8M | 0.5% | SFT |
| Routing / catalogue | 3M | 0.2% | specialist |
| **Total** | **~1.56B** | 100% | |

The manifest says "2B total", but the rows sum to **~1.56B**: about **440M is
unallocated**. That is the first finding. Either the 2B was a round number, or the
specialised rows are meant to be repeated — but repetition is not the same as a
subject budget, and it must be stated.

## Tokens per parameter

| tier | at 1.56B | at 2B | Chinchilla ~20× |
|---|---:|---:|---|
| Nano 46M | 34 | 43 | over-trained |
| Small 111M | 14 | 18 | near, slightly under |
| Base 598M | 2.6 | 3.3 | far under |
| Large 1013M | 1.5 | 2.0 | far under |

This is the second finding: **the budget is Small-centric.** A 2B-token run can
train Small close to the compute-optimal range; Base and Large are an order of
magnitude short. They cannot be trained from scratch on this budget and expected
to beat a distilled model. Their realistic path is **distillation and continued
pretraining** from the teacher, not 2B from random initialisation.

The top-1 MoE makes "tokens per parameter" optimistic for Large: only one expert
is active per token, so tokens per **active** parameter is higher. The active
count is not in the tier table; it should be, before the ratio is used as an
argument.

## Specialists: params against their own data

| model | params | data | tokens/param |
|---|---:|---|---:|
| Armor L1 | 2.2M | safety 9M | ~4,000 |
| Router (Nano) | 46M | routing 3M | ~65 |
| Embedding head | 197k | pairs, not tokens | — |
| Draft | 20–30M | distilled, no separate corpus | — |
| Decision head | small | control traces | — |

A classifier is data-rich per parameter; the chat tiers are data-poor per
parameter at Base/Large. Treating "tokens per parameter" as one number across
both is how a plan looks balanced when it is not.

## What the distribution means

1. **Language is half the corpus; code is a fifth.** For a Rust/Nix harness that
   is defensible, but it is still a general-purpose model with a code bias, not a
   code model.
2. **The harness-specific part is ~22%** (SFT + tools + souls + docs + long +
   self-gen + safety + secure + patterns + theory + learning + routing). That is
   large enough to shape the model, small enough that it must be **oversampled in
   the SFT phase**, not merely present once.
3. **Base/Large need a different plan.** Either more tokens, or distillation plus
   continued pretraining. "2B for everyone" is not a plan for a 1B model.
4. **The 440M gap is a decision, not a rounding error.** Fill it with language and
   code (more general capability), or with harness data (more specialisation), or
   leave it; the eval decides, not the table.

## Recommended next decisions

| decision | why |
|---|---|
| Set a per-tier token budget, not one 2B number | Small and Large cannot share a budget meaningfully |
| State the SFT repetition factor per specialised set | 9M of safety tokens seen once is not the same as 27M seen three times |
| Fill or explicitly leave the 440M | an unallocated gap becomes accidental imbalance |
| Add active-parameter counts to the tier table | the MoE ratio is otherwise misleading |
| Measure a per-subject eval (German, Rust, Nix, tools, security) | an aggregate score hides a subject regression from oversampling |

## Measured gaps (2026-11-29)

The audit above is about written targets. This section is about the bytes we actually have.
Method: `training_data.jsonl.zst` (650 MB compressed, schema `{text, meta.pile_set_name}`)
was streamed and sampled — 70 396 documents / 382 M characters for the source shares, the
first ~35 600 documents for the keyword rates. These are **measurements on that file**, not
targets.

| source | share of text |
|---|---:|
| Pile-CC | 24.3 % |
| PubMed Central | 18.5 % |
| ArXiv | 11.7 % |
| Github | 9.9 % |
| FreeLaw | 7.9 % |
| StackExchange | 6.8 % |
| Wikipedia (en) | 5.4 % |
| USPTO Backgrounds | 4.7 % |
| PubMed abstracts | 4.0 % |
| DM Mathematics | 1.6 % |

**42.8 % of the text is archival** (PubMed Central + ArXiv + FreeLaw + USPTO). That is recall
of facts that go stale, and a tool returns them on demand.

Keyword prevalence over 35 624 documents:

| signal | documents | share |
|---|---:|---:|
| fenced code block | 76 | 0.2 % |
| Python `def` | 222 | 0.6 % |
| **Rust `fn`** | **5** | **0.0 %** |
| `import` | 774 | 2.2 % |
| JSON object | 320 | 0.9 % |
| SQL | 228 | 0.6 % |
| `assert` | 349 | 1.0 % |
| error trace / compiler error | 45 | 0.1 % |
| math expression | 264 | 0.7 % |
| **tool call** | **0** | **0.0 %** |

The corpus contains no tool calls at all, five Rust functions, and one document in a thousand
with an error trace. Those are the three capabilities the harness needs most.

## Proposed allocation of the unallocated ~440M

| slice | format | source | tokens | gap it closes |
|---|---|---|---:|---|
| Harness wire format | exact system prompt, tool schemas, role sequence, special tokens as the runner emits them | generated from the workflow files | 20–40 M | tool calls are 0 % of the corpus |
| Tool trajectories | `(state, action, observation, next)`, including failures and the recovery | teachers run through the harness | 80–120 M | act → observe → revise |
| Observation parsing | real error text → the extracted fact (`E0308`, `test_total`, `exit=1`, missing flake input) | rustc index, cargo/clippy, pytest, nix build logs, git | 40–60 M | error traces are 0.1 % |
| Rust + Nix | std docs, `E0xxx` explanations, clippy lints, cargo book, nixpkgs manual, Nix errors | documentation corpora | 60–80 M | Rust `fn` in 5 of 35 k documents |
| Revision pairs | failing attempt + the diff that fixed it | repository history (`fix:` commits, reverts), review threads | 30–50 M | the second attempt, not the first |
| Abstention | unanswerable-from-context → “I don't know, search for X”; states where no tool applies | synthetic + out-of-scope runs | 15–25 M | without it the model always calls something |
| Partial-output handling | empty `content` with `tool_calls`; `finish_reason=length`; `reasoning_content` only; 429 + `Retry-After` | the failure shapes observed in production | 5–10 M | met today for the first time at runtime |
| Structured formats | JSON-schema conformance, unified diffs, patch application, TOML/YAML/CSV extraction | synthetic + real | 20–30 M | formats are learnable |
| Review comments → edits | reviewer sentence → the exact change made | review threads | 15–25 M | how the loop actually corrects itself |
| Exact arithmetic | expression + exact result + the CALM program computing it | synthetic | 10–20 M | derivation pairs, not answers |
| German SFT/tools | the SFT and tool slices in DE, not only prose | translated/authored | 20–30 M | EN+DE is claimed; DE is prose-heavy today |
| Long-running mechanics | compaction, handoff, resume, checkpoint-refusal text, incidents | harness production text | 10–15 M | the 20 M slice lacks the harness vocabulary |
| **total** | | | **330–500 M** | ≈ the unallocated budget |

Two additions that are easy to miss:

- **`failure_class` vocabulary** — `model_no_action`, `protocol_error`, `timeout`,
  `provider_error`, `harness_error`, with labelled examples. It teaches a router to separate
  “my fault” from “the world's fault”, which decides retry versus escalate.
- **Negative tool calls** — unknown tool name, missing required argument, `arguments` as an
  object instead of a JSON string, with the provider's rejection beside it.

## Structural rule for every row above

Generate the slice **through the harness**, so the bytes trained on are byte-identical to the
bytes seen at inference: same prompt layout, same tool ordering, same error strings. A corpus
that is *about* tool calling but formatted differently from the runner is worse than useless
at 111M — it teaches a format that never appears.

## What not to add

- More archival prose: 42.8 % of the current text is already supervision spent on stale facts.
- Opinion and heuristic collections (Hacker Laws and similar): fluency without capability, and
  CC-BY-SA share-alike text in a permissively released weight set is a licence risk for no
  return.
- Unverified chain-of-thought traces: they teach plausible reasoning with no ground truth and
  make a model sound better while measuring worse.

## Caveat

No source has been fetched; `source-index.md` still marks every row `planned`.
The corpus builder v1 is local-file only. These are targets and shares, not a
corpus. The first real build will show the actual distribution, and it will differ.
