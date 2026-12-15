# Eval runner command

Status: **implemented and tested on synthetic tokenizer fixtures.** Spec:
`eval-runner.md`. Base: `feat/train-cli` @ `8725d93` (eval/tokenizer
foundation included).

## Behaviour

`ferrisres eval --suite tokenizer --model <tokenizer-dir|tokenizer.json> --out <json>`
runs one suite, writes the record in the documented shape, prints the counts,
and exits non-zero when a case fails. The tokenizer suite needs no trained
model: it runs deterministic round-trip and fertility cases against a
tokenizer artefact (built-in fixtures by default, or `--fixtures <json>` for a
fixture suite). `--model` accepts a tokenizer artefact directory or
`tokenizer.json`; `--tokenizer` overrides it explicitly. Spec flags
`--suite`, `--repeats` (default 1), `--seed` (default 0), `--out` are
supported, plus `--fixtures` and `--device` (default `cpu`).

Named refusals: `eval_suite_unknown`, `eval_suite_empty` (empty suite name or a
fixture suite with zero cases), `eval_tokenizer_required`,
`eval_tokenizer_load_failed`, `eval_fixtures_invalid`,
`eval_repeats_invalid`. Failed cases leave the record written with each
failure's `case` and `reason`; the CLI prints `suite=... cases=... passed=...
failed=...` and exits with `eval_suite_failed`.

## Files

- `src/eval/runner.rs` (new) — suite dispatch, exact record structs with serde,
  tokenizer suite over fixtures, named errors, UTC timestamps, git commit lookup.
- `src/eval/mod.rs` — exports the runner.
- `src/main.rs` — the `Eval` command (`ferrisres eval`) and its flags; existing
  `evaluate` (held-out + legacy Gemma) is intact.
- `src/tokenizer/mod.rs`, `src/tokenizer/validate.rs` — extracted
  `fertility_text` and `check_roundtrip` helpers so the runner reuses the
  existing fertility and validation logic rather than duplicating it.
- `tests/eval_runner.rs` (new) — tokenizer/CLI fixtures.
- `docs/eval-runner.md` — implementation status, command, fixture format, gaps.

## Tests and results

```
CARGO_TARGET_DIR=/home/shift/code/ferris-target-eval-runner CARGO_BUILD_JOBS=2 \
  nix develop --command cargo check --all-targets
# result: Finished dev profile (only the 5 pre-existing unrelated warnings)

CARGO_TARGET_DIR=/home/shift/code/ferris-target-eval-runner CARGO_BUILD_JOBS=2 \
  nix develop --command cargo test --test eval_runner
# result: 3 passed; 0 failed
```

`tests/eval_runner.rs` covers:

1. `eval_runner_writes_counts_and_fails_on_a_failed_case` — fixture with two
   passing and one failing case exits non-zero, prints `passed=2 failed=1` and
   writes `cases=3, passed=2, failed=1`, the failing case's reason, exact
   record keys, and count/fertility metrics.
2. `eval_runner_rejects_an_empty_suite` — a zero-case fixture is refused with
   `eval_suite_empty` and no record; an unknown suite is refused with
   `eval_suite_unknown`.
3. `eval_runner_default_tokenizer_fixtures_pass_and_write_the_record` — built-in
   fixtures pass, repeats/seed/device are recorded, and the record shape is exact.

Regression checks also run: `tests/eval_foundation.rs` 5 passed; `tests/tokenizer_32k.rs`
7 passed. The committed 32k artifact was also run directly:
`eval --suite tokenizer --model artifacts/frs-tokenizer-32k/0.1.0` gives
cases=6 passed=6 failed=0 and the frozen tokenizer SHA.

## Out of scope (remaining)

- Other suites (`gates`, `harness`, `long-horizon`, `modes`, `kd`, `safety`,
  `unseen`) and `--suite all` (currently refused as `eval_suite_unknown`; no
  skipped-suite field exists in the fixed record schema).
- CI hook, baseline file, model loading, and model judge.
- Tokenizer fertility thresholds against the 151k teacher are not enforced
  because no teacher artefact/token count is available; the fixture metric
  checks tokens/byte against each case's `max_tokens_per_byte`.
