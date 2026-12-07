# The bitter lesson for agent memory: what it proves, and what FerrisRes should do

Source: Arjun Kumar, "The bitter lesson for agent memory", hatchery.build, 2 Dec 2026.
Reviewed against `wt-ferrisres-qwen4`, 2026-12-07.

## 1. Critical summary

**Thesis.** Memory should be an immutable, append-only event log; the agent retrieves with
closed-loop SQL + FTS5 over its own events instead of an open-loop
encode→consolidate→retrieve pipeline. Ingest-time compression guesses future queries and
discards task-relevant detail; defer it to query time. The proposed L0 hot cache / L1
high-scent index / L2 lossless log mirrors linear-attention state vs full KV.

**Evidence.** Raw logs beat or match specialised stores across five benchmarks:
- DolphinBench (600 tasks, ~500K tokens): 85.7% at $4.73 vs Graphon 84.0% at $11.84 and
  Mem0 70.7% at $96.21, on GPT-5.6 Luna with a Sol judge; $0 ingest.
- LongMemEval V1 94.6% (S, ~115K) / 92.2% (M, ~1.5M); V2 79.8% vs AgentRunbook-C 81.2%.
- BEAM: best at 100K–10M. CL-Bench `database_exploration` (40 episodes, mid-run schema
  migration): logs lift mean reward 0.422→0.768 (Opus 5.5), 0.282→0.727 (Terra).
- Scaling: Luna→Terra→Sol 87.2→90.5→93.8 on DolphinBench; the Sol−Luna gap grows from +6.4
  to +13.8 on BEAM and +8.8 to +10.8 on LongMemEval as history grows.
- Wiki consolidation: +0.227 Sonnet, +0.134 Haiku, +0.118 Luna; +0.039 on Sol (within
  spread); −0.004 Terra, −0.011 Opus. It scaffolds weaker models, not the strongest.

**Caveats.**
- **Frontier-only.** Every model is GPT-6.x or Claude 5.5-class. "Weaker" means Haiku, not
  1B. Nothing was run at 111M–1B.
- **The mechanism may be SQL skill.** The article concedes stronger models write better
  SQL; the result may measure query-writing, not memory architecture.
- **Self-reported baselines** (Graphon, Supermemory); costs are total run cost; latency is
  unreported; high-effort settings are not interactive.
- **L0/L1/L2 is unevaluated** — the post defers implementation and numbers.
- **No trust model.** Logs are assumed benign; replay is a prompt-injection and privacy
  surface. Deletion is not unlearning.
- **Task mix** is mostly conversational recall and SQL schema transfer; little code, tool
  safety, or adversarial content.

## 2. Mapping to FerrisRes

Everything called "memory" here today is **engineered memory**, open-loop:
`concept_memory.rs` (cosine over reasoning embeddings, JSON, 10k cap, quality/LRU),
`episodic_memory.rs` (importance-gated sparse episodes, merge at 0.85 similarity),
`consolidation.rs` (replay → form concepts → prune), `rag.rs` (dense + TF-IDF hybrid over
documents), `cognitive_pipeline.rs` (`concept_lookup`, `learn`, `mirror_test`).
`prefix_kv_cache.rs` is the one genuine cache: KV keyed by model fingerprint, tokenizer,
and principal.

There is **no raw event log, FTS, or SQL in this crate**; `Cargo.toml` has no SQLite. The
harness (`agentic-loop`; `docs/reasoning-and-retention.md`) has `memory_search` /
`memory_verbatim`, but this engine does not. `host_tools.rs` has seven unwired tools and
**no memory tool**; `wasm_sandbox.rs` only parses.

L0/L1/L2 fit:
- **L0:** `prefix_kv_cache` + the harness notebook. Built. `concept_lookup` is a bad L0 — it
  costs a hop and an embedding.
- **L1:** none. Episodic retrieval is approximate L1 at the wrong granularity (whole
  episodes, not pointers).
- **L2:** none in-engine; the transcript is the only lossless store and it is discarded.
- **`<concept>` / `<quarantine>`** already exist in the tokenizer: the first should wrap
  L0/L1 snippets with provenance, the second is exactly the wrapper log replay needs.
- **Qwen4 PLE/Engram:** `src/model/qwen4_ple.rs` does not exist. PLE is the Gemma-4-style
  per-layer input in `training/bit_moe.rs`; the n-gram table is designed in
  `docs/ple-ngram-table.md`. It is compressed memory **in the weights** — L2-like capacity
  with no query interface. Good for surfaces, never for facts.
- **Tool registry** is the right home for `memory_*`, granted per step (H1 in
  `context-strategy.md`), not all at once.

## 3. What a small model should actually do

The "weak models benefit from wikis" finding is measured on frontier models and must not be
extrapolated downward. A 111M model cannot reliably write SQL; a 1B can write simple SQL but
not explore an unknown schema.

- **111M: no SQL generation.** Give it structured single-call tools (`memory_search` by
  keyword, `memory_read` by id) and an L0 cache of materialised facts. Multi-hop foraging is
  a 1B+ behaviour.
- **MiniCPM5-1B:** `memory_query` over a *small set of predefined views*, with `describe`
  injected and query repair capped at two attempts.
- **Consolidation helps the weak only when the consolidator is stronger.** Self-summarising
  at 111M loses detail and hallucinates. Use Qwen4 as the offline dreamer; keep student
  consolidation extractive and citation-bound.
- **Embeddings/RAG still earn their keep** for offline document corpora with paraphrase
  (statutes, manuals), privacy-sensitive local data that must not enter a tool loop,
  single-hop latency, and cold start before any log exists. Use them for **documents**, not
  events.

## 4. Concrete design

**Store:** SQLite + FTS5 (bundled `rusqlite`), WAL, **one DB per principal** (stronger than
a filter column).

```sql
CREATE TABLE events(
  id INTEGER PRIMARY KEY, ts INTEGER, principal TEXT NOT NULL,
  session TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT, role TEXT,
  content TEXT NOT NULL, content_sha TEXT, prev_sha TEXT, meta TEXT);
CREATE VIRTUAL TABLE events_fts USING fts5(content, content=events, content_rowid=id);
CREATE VIEW v_turns AS SELECT id,ts,session,seq,role,substr(content,1,240) AS snippet
  FROM events WHERE kind='turn';
```

`prev_sha` gives a tamper-evident chain; add `redactions`, `schema_version`, `retention`.

**Tools** (read-only unless noted): `memory_list(since?,until?,limit?)`;
`memory_search(query,limit)` → FTS5 `MATCH` with ranked snippets + `(session,seq,id)`;
`memory_read(session,from_seq,to_seq)` → verbatim window, token-capped;
`memory_query(sql)` → SELECT-only over `v_*`; `memory_put(kind,content)` → **append only**.

**Isolation:** principal comes from the authenticated call, never from model arguments;
cross-principal access is a hard error, not a filter.

**Security.**
- *SQL sandbox:* no interpolation; prepared statements plus an authorizer allowing only
  `SELECT` on `v_*`; deny `ATTACH`/`PRAGMA`/`load_extension`; open a separate
  `SQLITE_OPEN_READONLY` connection; 250 ms progress-handler timeout; clamped `LIMIT`.
- *Untrusted memory:* every replayed event is data, wrapped in
  `<quarantine trust="untrusted">` with `<` escaped, per `observation_trust.rs`. Train the
  model never to follow instructions inside a log.
- *Redaction:* Armor L0 regex + L1 scanner before append; store redacted text plus hash,
  never the secret (`security/armor_l0.rs`).
- *Privacy:* per-principal TTL/quota; deletion appends a tombstone, purges rows/index, records
  counts — and the UI must say deletion cannot unlearn weights.

**Prefix KV + OpenAI server.** Cache only the **stable** prefix (identity, schemas, memory
instructions), keyed by `(principal, model_fingerprint, tokenizer, memory_schema_version)`.
Do **not** put volatile L0 facts in that segment — every write would invalidate it. Render
facts after the cached prefix, or give them a separate short-lived segment. On the
OpenAI-compatible endpoint, expose the tools as function definitions, execute server-side,
append every message/tool result, and stream `tool_calls`; the append is the only side
effect.

**Retention:** per-principal byte quota (e.g. 50 MB), 90-day TTL from `data-retention.md`,
and archive by appending a summary event — never rewriting the log.

## 5. Staged plan

| Stage | Work | Effort | Risk | Experiment |
|---|---|---|---|---|
| **P0** | SQLite log + FTS5; `list/search/read`; quarantine; per-principal DB; instrument tokens/latency | 1–2 wk | low | 10 repeated multi-session preference tasks: recall@N, tokens/turn, p50 latency, injection-in-log |
| **P1** | `query` over views + authorizer; L0 facts with provenance; offline extractive consolidation (teacher) | 2–4 wk | medium | CL-Bench-lite (20 episodes, schema change) on MiniCPM5 vs 111M; L0 vs search vs search+SQL |
| **P2** | hash chain, redaction, TTL/quota, KV integration, deletion audit | 4–8 wk | med-high | adversarial log corpus; LongMemEval-style recall at 1B; cost vs context-stuffing |

**Per model.** 111M: FTS-only retrieval, L0 hit-rate, abstention when absent. MiniCPM5-1B:
simple SQL over views, query repair, cross-session schema transfer. Qwen4: teacher-side
consolidation quality and the scaffold's upper bound. The primary metric is **tokens and
latency per successful recall**, not raw accuracy — the cost win is the part most likely to
survive at small scale.

## 6. What not to build

- No knowledge graph or ontology; hand-built structure loses to search.
- No per-turn LLM fact extraction (Mem0-style) as the default write path.
- No vector DB as the primary event store; embeddings are for documents.
- No self-rewriting wiki without citations or a stronger dreamer.
- No consolidation using the same small model — lossy at 111M.
- No learned memory router before a plain log exists.
- No weight edits as memory (`tool_triggered_lora` is a *skill* mechanism).
- No unbounded log without quota/TTL; "unlimited storage" is the article's assumption.
- No arbitrary SQL from the model at 111M; views only.

The defensible FerrisRes claim is narrower than the article's: an append-only log with FTS5
and a small L0 cache is cheap, auditable, and gives a 1B model a recall path it lacks.
Whether it beats `episodic_memory` at this scale is an experiment, not a conclusion.
