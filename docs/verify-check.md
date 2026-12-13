# The `frs/verify` commit status

`main` is protected by a required status check named **`frs/verify`** with
`app_id: null`. The repository's real CI job, `Check + Clippy + Tests`, does
run, but a workflow check and a commit status are different objects: a workflow
check carries the GitHub Actions app id, so it cannot satisfy a required status
whose app id must be null. Until something posted `frs/verify`, every pull
request was blocked even when CI was green.

`scripts/verify-ferrisres.sh` is that something. It runs the suite against one
named commit and posts a commit status through the REST API using a user token.
A status created that way has no app id, which is exactly what branch protection
asks for.

## The rule this check exists to protect

**The status must describe a run of the named SHA.** Never post `success` for a
commit whose tests you did not run, and never post a result from one commit
against another. The script enforces this in four ways:

1. It resolves the requested revision to a full commit SHA.
2. It refuses a SHA that is not a commit in the repository.
3. It refuses a SHA that is not the tip of a branch advertised by
   `git ls-remote --heads origin`, so it cannot vouch for code nobody has.
4. It runs the suite in a detached worktree of that SHA when the SHA is not the
   current `HEAD`, and it refuses to call a run with zero reported tests a
   success.

A dry run posts nothing and claims nothing. Its payload uses the valid state
`pending` as a placeholder because no suite ran; it is not evidence.

## Token

Export `GITHUB_TOKEN` for that one command:

- classic personal access token with **`repo:status`** (the broader `repo`
  scope also works), or
- fine-grained token with **Commit statuses: write** on this repository.

The script refuses by name when `GITHUB_TOKEN` is absent or empty. It never
prints the token, never puts it on a command line, and writes the request header
to a mode-600 file in a private scratch directory that is removed on exit. Do
not commit the token, put it in `.envrc`, or paste it into a task description.

## Commands

Verify a pull request's head commit:

```bash
GITHUB_TOKEN=... scripts/verify-ferrisres.sh --pr 160
```

Verify a specific commit:

```bash
GITHUB_TOKEN=... scripts/verify-ferrisres.sh --sha <full-or-abbreviated-sha>
```

Show the command and payload without running or posting:

```bash
GITHUB_TOKEN=... scripts/verify-ferrisres.sh --sha <sha> --dry-run
```

Use a different test command (for a narrower change, or a host without `nix`):

```bash
GITHUB_TOKEN=... scripts/verify-ferrisres.sh --sha <sha> \
  --test-cmd 'cargo test -p ferrisres --lib --locked'
GITHUB_TOKEN=... scripts/verify-ferrisres.sh --sha <sha> --no-nix
```

The documented default, and the one that counts as this check, is:

```bash
nix develop --command bash -c "cargo test --workspace --locked"
```

`--test-cmd` replaces only the inner command; the `nix develop` wrapper stays
unless `--no-nix` is given. If you use a narrower command, say so in the pull
request: a green status from a subset is not the same claim as the default.

## What the script does

1. Resolves `--pr` to its head SHA, or uses `--sha`, or `HEAD`.
2. Validates the SHA against the local object store and against the tips of
   `origin`'s branches.
3. Runs the suite in the current checkout when it is at that SHA, otherwise in
   a detached worktree at `target/verify/worktrees/<sha>`.
4. Captures the complete output at
   `target/verify/logs/<sha>-ferrisres.log`.
5. Parses the result:
   - success: `All tests passed (<n> passed, <s>s)`
   - failure: `Failed: <last failing test> (exit <code>)`
   - timeout: `Timed out after <n>s: <last failing test>`
   - compile failure: `cargo test failed (exit <code>): <last error line>`
   - infrastructure failure: `nix not found; suite not run for this SHA`
6. POSTs to
   `https://api.github.com/repos/shift/FerrisRes/statuses/<sha>` with:

   ```json
   {
     "state": "success",
     "context": "frs/verify",
     "description": "All tests passed (123 passed, 240s)",
     "target_url": "file://host/path/to/target/verify/logs/<sha>-ferrisres.log"
   }
   ```

   `description` is capped at 140 characters. `target_url` defaults to a
   host-local `file://` URL; set `VERIFY_TARGET_URL` to a CI or artifact URL if
   reviewers need to open it from another machine.

The default repository is `shift/FerrisRes`; `--repo` overrides it. The required
context is `frs/verify`; `--context` exists for testing and should not be
changed for the protected branch.

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | success posted, or dry run completed |
| 1 | suite failed; `failure` posted |
| 2 | usage, environment or PR-resolution error; nothing posted |
| 3 | SHA unknown or not the tip of a pushed branch; nothing posted |
| 4 | the status POST itself failed |
| 5 | `error` posted because the suite could not be run (for example `nix` missing) |

A failed test still posts `failure`. That is deliberate: a red result is
evidence, and leaving the PR with no status hides the failure.

## Cargo.lock

The check uses `--locked`. `Cargo.lock` is listed in `.gitignore` but is tracked
at `main` (the ignore rule does not affect already-tracked files). A branch that
does not contain the lock cannot pass `--locked`; commit the lock on that branch
rather than dropping `--locked`, which would let the resolver change
dependencies between the run and the merge.

## Relation to the older gate scripts

- `verify.sh` runs several checks (fmt, clippy, tests, frontend), writes an
  evidence record to `target/verify/<sha>.json`, and exits non-zero on failure.
- `scripts/verify-status.sh` posts a status from such an evidence record.
- `scripts/verify-ferrisres.sh` is the one-command runner and poster for the
  required `frs/verify` context. It does not read the evidence file; it posts
  only from the run it performed itself.

When both are used, run `verify.sh` for the full gate and this script for the
required status. Do not post a status from an evidence file and then edit the
branch: the status is bound to the SHA that was built.

## Tests

```bash
bash scripts/tests/verify-ferrisres-test.sh
```

The tests replace `nix`, `curl` and `gh` with fakes and use a local bare
repository as `origin`, so they make no network request and use no real token.
They cover:

- success posts `success` with the passed count;
- failure posts `failure` with the last failing test in the description;
- a missing token is refused by name before anything runs;
- an unknown SHA is refused;
- a local commit that is not on a pushed branch is refused;
- `--dry-run` prints the command and payload and makes no request;
- `--pr` resolves the head SHA and posts against it;
- a non-`HEAD` SHA is tested in a worktree of that exact commit;
- the `gh` transport posts the same payload;
- a command that reports zero tests posts `error`, not `success`.
