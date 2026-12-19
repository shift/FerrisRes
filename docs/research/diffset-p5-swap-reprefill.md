# Diffset follow-up — mid-session overlay swap under the KV contract

**Phase:** follow-up to P4 (criterion #8's "re-prefill cost after swap" was
previously recorded as a gap: no mid-session swap path existed).
**Host:** `gw` (`shift@192.168.1.148`), Intel i5-8400T, CPU path, no GPU.
Runs under `systemd-run --user --scope -p MemoryMax=6G`, `nice -n 19`,
`ionice -c3`, `RAYON_NUM_THREADS=3`. Gateway showed no degradation.

## What was added

- `ModelTeacher::swap_sparse_overlay_and_reprefill`
  (`src/model/model_mapper.rs`): the KV contract, enforced in code. A
  mid-session overlay swap **flushes the KV cache and re-prefills** the
  prompt under the new correction (stale K/V were computed under the old
  weights). Entry preconditions are validated against the base before the
  re-prefill; on mismatch the previous overlay is restored and the error
  names the reason. Returns the last-position logits and the flush +
  re-prefill wall time, so the contract's cost is recorded, not estimated.
- Test `sparse_overlay_gw_swap_reprefill` (env-gated, `#[ignore]`), run on
  gw over the frozen 20-prompt corpus.

## Results [M]

Run: `FERRISRES_MINICPM_GGUF=~/models/MiniCPM5-1B-Q4_K_M.gguf
FERRISRES_PROMPT_CORPUS=docs/research/diffset-prompt-corpus.txt
cargo test --release --ignored sparse_overlay_gw_swap_reprefill -- --nocapture`
on gw. Overlay A = `blk.0.q_proj[0,0] += 100.0` (large enough to change
greedy output, so the negative control is unambiguous).

Per prompt, all 20/20:

1. Cached prefill under the base equals the full forward's last position
   (cached path sanity). **PASS**
2. Swap to A mid-session (flush + re-prefill) → logits **bit-identical** to
   a fresh run that started with A attached. **PASS** — the flush +
   re-prefill is exactly correct, not approximately correct.
3. Negative control: swapping **without** flushing, then feeding the same
   token to both paths, changes the decode logits (stale K/V are
   observably wrong). **PASS** — the flush is load-bearing.
4. `reprefill_ms` (flush + re-prefill wall time):
   **min 194.2 / median 242.6 / mean 252.8 / max 317.6 ms**.

The existing identity gates (a)–(d) were re-run on gw after the change and
still pass (48.7 s, unchanged).

## Test bug found and fixed en route (recorded, not hidden)

The first version of the negative control compared 8-token greedy decode
sequences between the flushed and no-flush paths. It failed on prompt 9:
a rank-1 correction can leave the first tokens of some prompts unchanged,
so sequence divergence is not a deterministic property. The control was
rewritten to isolate KV staleness: same input token, flushed vs stale KV,
asserting the decode **logits** differ. The identity assertions were never
affected.

## What this does NOT claim

- No new capability row. This closes the KV-contract gap in the Row A
  infrastructure; Row B remains BLOCKED.
- The re-prefill cost is a wall-clock cost on a production gateway
  (single run, ±2–3% noise band); it is recorded, not gated.