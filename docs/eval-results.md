# Evaluation results (Hugging Face Hub YAML)

Status: **implemented writer, 2026-12-11.** `ferrisres eval-results` writes one
entry in the Hub's `.eval_results/*.yaml` format. It records a score; it does
not run a benchmark. The suite/record runner remains a specification
(`eval-runner.md`).

Reference: <https://huggingface.co/docs/hub/en/eval-results> and the canonical
example <https://github.com/huggingface/hub-docs/blob/main/eval_results.yaml>.

## Schema

A file under `.eval_results/` is a YAML **sequence**. Each element is one
result:

```yaml
- dataset:
    id: cais/hle                  # required; Hub dataset id (must be a Benchmark)
    task_id: default              # required; task id from the dataset's eval.yaml
    revision: 5503434ddd...       # optional; dataset revision/commit
  value: 20.90                    # required; finite number
  verifyToken: <token>            # optional; Hub signature, not produced by FerrisRes
  date: "2025-01-15"              # optional; YYYY-MM-DD or RFC 3339
  source:                         # optional
    url: https://...              # required if source is present
    name: Eval traces             # optional
    user: SaylorTwift             # optional
    org: cais                     # optional (accepted by the Hub example)
  notes: "no-tools"               # optional
```

Only the required fields:

```yaml
- dataset:
    id: Idavidrein/gpqa
    task_id: gpqa_diamond
  value: 0.412
```

Validation performed by `ferrisres::eval_results`:

| rule | behaviour |
|---|---|
| `dataset.id` | non-empty after trimming. A Hub id is conventionally `owner/name`, but local ids are accepted so a result can be prepared before registration. |
| `dataset.task_id` | non-empty after trimming |
| `value` | finite; `NaN`, `inf` and `-inf` are rejected |
| `source.url` | non-empty whenever `source` is present |
| `date` | exactly `YYYY-MM-DD` or an RFC 3339 datetime; anything else is rejected. Emitted double-quoted, because YAML 1.1 parsers otherwise resolve a plain date to a timestamp rather than a string |
| file name | plain name, no path separators; `.yaml` is appended when missing |

Errors are returned as `EvalResultsError`; validation never panics.

The module is **write-only**: it emits this fixed schema with a small built-in
emitter rather than depending on a general YAML parser. The CLI only writes, so
reading existing `.eval_results` files is not supported.

## CLI

```bash
ferrisres eval-results \
  --dataset-id cais/hle \
  --task-id default \
  --value 20.90 \
  --date 2025-01-15 \
  --source-url https://huggingface.co/spaces/me/eval-traces \
  --source-name "Eval traces" \
  --source-user me \
  --source-org my-org \
  --notes "no-tools"
```

This creates:

```
./.eval_results/cais-hle-default.yaml
```

Flags: `--dataset-id`, `--task-id`, `--value`, `--revision`, `--date`,
`--source-url`, `--source-name`, `--source-user`, `--source-org`, `--notes`,
`--out-dir` (default `.`), `--filename` (default a stable slug such as
`cais-hle-default.yaml`).

The command creates `.eval_results/` when absent and writes atomically: it
writes a temporary file in the same directory, flushes it, then renames it over
the target. An existing file with the same name is replaced. It prints the path
it wrote.

To commit the result, copy or commit the file into the model repository:

```bash
mkdir -p /path/to/model-repo/.eval_results
cp .eval_results/cais-hle-default.yaml /path/to/model-repo/.eval_results/
```

## Mapping to an eval run

| eval-run record (`eval-runner.md`) | eval-results entry |
|---|---|
| model weights / code commit / device | implied by the model repo and `revision`; not encoded per entry |
| suite (for example `harness`) | `dataset.id` must name the registered Benchmark that hosts the leaderboard |
| task inside a suite | `dataset.task_id` |
| metric value for that task | `value` |
| run start/finish | `date` (single date or datetime) |
| reports/logs location | `source.url` (plus optional `name`, `user`, `org`) |
| run notes, tools/no-tools, repeats | `notes` |
| suite version | no Hub field; keep it in `notes` or the source report |
| `verifyToken` | only the Hub's auditable runner can mint it |

One Hub entry carries one metric for one task. A multi-metric suite produces
several entries (one file or several entries in one sequence file).

## Caveats

1. **The dataset must be a registered Benchmark for aggregation.** Any dataset
   id is syntactically valid, but the Hub only shows the result on a leaderboard
   when the dataset has the Benchmark tag and an `eval.yaml`. Until then the
   file is just a well-formed record.
2. **`verifyToken` is not produced by us.** The field exists in the schema and
   the struct carries it, but FerrisRes cannot sign a Hub-verifiable run and the
   CLI does not set it. Results written here are unverified/community results.
3. **This is a format writer, not a benchmark harness.** The eval suite and
   record runner described in `eval-runner.md` is still a specification. There
   is no `ferrisres eval --suite` command yet, so a real suite run must be
   produced by other means and its score passed to `eval-results`.
4. **`--out-dir` writes locally.** The command does not clone, commit or push a
   model repository, and it does not call the Hub API.
5. **No Hub submission was tested.** The output is checked against the
   documented schema with exact golden strings and a YAML 1.1 parser; it has
   not been uploaded to a real Benchmark leaderboard.

## Tests

The module's unit tests (`cargo test --lib eval_results`) cover exact YAML for
the minimal and full spec entries, date quoting, special characters in `notes`
and `source.name`, strings that would resolve as non-strings, optional-field
omission, non-finite values, empty source URLs, valid and invalid dates, the
top-level sequence shape, the stable default file name, and the atomic writer.
