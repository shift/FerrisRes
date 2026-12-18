# FerrisRes verification gate: `frs/verify`

## Why this exists

The GitHub Actions jobs for this repository do not start reliably: runs end with
zero steps and there is no self-hosted runner. A required check that cannot run
makes pull requests unmergeable. This gate runs the same checks locally, records
the result per commit, and publishes it as the `frs/verify` commit status.

FerrisRes is public, but the API write did not succeed on 2026-11-29: `GET
.../branches/main/protection` works, while `PATCH` (and
`PUT .../protection/required_status_checks`) returns `404 Not Found` with this
login even though `repos/shift/FerrisRes` reports `permissions.admin: true`.
The script prints the exact command and exits non-zero. Until an admin applies
it, `frs/verify` is visible on commits but GitHub does not require it.

## Usage

```bash
scripts/verify.sh                  # fmt, clippy, tests (commands from the build map)
scripts/verify.sh --root <dir>     # verify another checkout
scripts/verify.sh --no-nix         # use the ambient toolchain
scripts/verify-status.sh "$(git rev-parse HEAD)"
scripts/protect-branch.sh
```

`[build.commands]` in `.agentic-loop/config.toml` supplies the `test` and `lint`
commands. They match `.github/workflows/ci.yml`:

- test: `cargo test --lib --no-default-features --features vulkan`
- lint: `cargo clippy --no-default-features --features vulkan -- -W clippy::correctness -W clippy::suspicious`

Formatting is `cargo fmt --check`. There is no `frontend/` directory, so the
frontend stage is recorded as `skip`.

## Evidence

`target/verify/<sha>.json` contains the SHA, branch, result, duration, host and
one record per check (`name`, `status`, `duration_seconds`, `command`,
`exit_code`). Logs are in `target/verify/logs/`.

`scripts/verify-status.sh` refuses to post `success` unless that record is a
pass for that exact SHA and no check failed. It sets `target_url` only when the
record is publishable (tracked at that SHA in a public repository).

## What is enforced

`scripts/protect-branch.sh` PATCHes only `required_status_checks`, keeps
`strict: true`, and reads the contexts back. It does not change reviews,
signatures, force-push or deletion rules. When the API refuses, it prints the
exact `gh api` command for an admin and exits non-zero; it never claims a change
it did not make.

## Rules

- Post status only from evidence, for that exact commit.
- One cargo invocation at a time (`pgrep -af 'cargo (build|test|chec)[k]'`).
- No secrets; `gh` uses the operator's login.
- A failing check is reported as a failure, not removed from the gate.
