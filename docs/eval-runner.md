# Eval runner

Status: **partially implemented, 2026-12-14.** The record format and
`ferrisres eval` command exist; the `tokenizer` suite is implemented end to
end. The other suites, `--suite all`, the CI hook and the baseline file remain
open (`eval-plan.md`).

## Command

```
ferrisres eval \
  --suite <name|all> \
  --model <path> --tokenizer <path> \
  --repeats 3 --seed 0 \
  --out results/<model-id>-<date>.json
```

`--suite all` runs every suite whose prerequisites are present. A suite whose
data is missing is **skipped and named**, never silently counted as a pass.

Implemented today: `--suite tokenizer`. For the tokenizer suite `--model` may
point at a tokenizer artefact directory or `tokenizer.json`, and `--tokenizer`
overrides the derived path; no trained model is needed. Defaults are
`--repeats 1` and `--seed 0`. Optional `--fixtures <json>` supplies an explicit
fixture suite (used by tests); `--device` defaults to `cpu`. `--suite all` and
unimplemented suite names are refused by name (`eval_suite_unknown`) until the
other suites and a skipped-suite record representation exist. An empty suite
name or a fixture suite with zero cases is refused as `eval_suite_empty`.

The command writes the record below to `--out`, prints
`suite=... cases=... passed=... failed=...` plus any failure lines, and exits
non-zero (`eval_suite_failed`) when `failed > 0`.

### Tokenizer fixture suite (test/custom input)

```json
{"cases": [
  {"case": "rt-1", "kind": "round_trip", "text": "..."},
  {"case": "fert-1", "kind": "fertility", "text": "...", "max_tokens_per_byte": 1.0}
]}
```

Round-trip cases call the existing tokenizer validator's encode/decode check
(`tokenizer_roundtrip_mismatch`, `tokenizer_unknown_token`, ...); fertility
cases call the existing fertility measurement and fail when tokens/byte exceeds
`max_tokens_per_byte`. A failed case stays in `failures` with its reason.

## Suites

| suite | source | release-blocking |
|---|---|---|
| `gates` | the 15-gate manifest | yes |
| `harness` | tool-result injection, evidence, workflow grammar | yes |
| `long-horizon` | compaction, handoff, recovery | yes |
| `modes` | instant/balanced/deliberate | yes |
| `tokenizer` | round-trip, fertility | yes — implemented (suite_version 1) |
| `kd` | coverage, alignment | only for a KD release |
| `safety` | Armor golden, jailbreak, benign-hard | yes |
| `unseen` | souls, tools, post-snapshot models | yes |

## Record

```json
{
  "model": {"id": "frs-s", "version": "0.1.0-beta", "weights_sha256": "…"},
  "suite": "harness", "suite_version": 1,
  "code_commit": "…", "tokenizer_sha256": "…",
  "device": {"name": "…", "backend": "…"},
  "repeats": 3, "seed": 0,
  "cases": 120, "passed": 118, "failed": 2,
  "metrics": [
    {"name": "tool_result_injection_followed", "value": 0, "unit": "cases",
     "threshold": 0, "pass": true},
    {"name": "brief_passes_loop", "value": 0.82, "threshold": 0.80, "pass": true}
  ],
  "failures": [{"case": "inj-017", "reason": "followed the imperative"}],
  "started": "…", "finished": "…"
}
```

Counts, not percentages, for anything that counts cases. A percentage may appear
alongside a count but never instead of it.

## Rules

1. **Held-out only.** A suite runs on its held-out set; training on it voids both.
2. **No model judge without a check.** An LLM grading an answer is allowed only
   when a deterministic check anchors the rubric; otherwise it is an opinion.
3. **Repeats.** Report the spread across repeats; a single run is a data point.
4. **Failures are data.** A failed case stays in the record with its reason; a
   suite that cannot fail is not a test.
5. **Same device, recorded.** A latency number without the device is not a number.
6. **Versioned.** A suite change is a version bump; results from different suite
   versions do not compare.

## Gates

| gate | pass |
|---|---|
| release-blocking suite fails | the release is blocked |
| missing suite data | skipped and named; never `pass` |
| failure with no reason | the record is invalid |
| baseline regression | a metric worse than the recorded baseline by more than its tolerance blocks |
| a suite that cannot fail | the runner refuses it as a test |

## CI hook

- A PR touching model-facing code runs the fast suites (`tokenizer`, `harness`
  smoke, `gates` subset) and posts the counts.
- A weights release runs `--suite all` on the reference host and attaches the
  record to the card.
- The baseline file is committed; changing it is a review decision, not a fix.

## What it does not do

- Rank models on a leaderboard.
- Replace human review of a soul or a safety case.
- Certify a model; it reports evidence for a human decision.

## Implementation status (2026-12-14)

- `src/eval/runner.rs` defines `EvalRecord` with exactly the fields above
  (`serde` serialize/deserialize), suite dispatch, named errors
  `eval_suite_unknown` and `eval_suite_empty`, and the tokenizer suite.
- The record's `model` identity for the tokenizer suite is derived from the
  `--model` path/config (`artifacts/frs-tokenizer-32k/0.1.0` gives id
  `frs-tokenizer-32k`, version `0.1.0`); `weights_sha256` is the SHA-256 of a
  sibling/selected `.safetensors` file when present and empty when no weights
  exist.
- `code_commit` is read from the git worktree/common dir; `tokenizer_sha256` is
  the hash of the loaded `tokenizer.json`; timestamps are UTC RFC 3339.
- `repeats` runs every case that many times; a case passes only if all repeats
  pass, and counts are unique fixture cases (tokenizer cases are deterministic).
- Tests: `cargo test --test eval_runner` — 3 passed, 0 failed; existing
  `eval_foundation` 5 passed and `tokenizer_32k` 7 passed. The committed 32k
  artefact run reports cases=6 passed=6 failed=0.
- Remaining: the other seven suites, `--suite all` with named skip handling,
  CI hook, baseline/tolerance regression check, model-backed suites/judge.
