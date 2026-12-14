#!/usr/bin/env bash
# Run the FerrisRes test suite for one commit and post the `frs/verify` status.
#
# WHY THIS EXISTS
#   Branch protection on `main` requires a commit status named `frs/verify`
#   with `app_id: null`. The repository's real CI (`Check + Clippy + Tests`)
#   does run, but a workflow check cannot satisfy a required *commit status*
#   with a null app id. Nothing posted that context, so every pull request was
#   unmergeable even when CI was green.
#
#   This script is the missing poster. It runs the suite against the named
#   commit, keeps the log, and posts a commit status through the REST API with
#   a user token (therefore `app_id: null`). The honesty rule is the point:
#   `success` is posted only after the suite actually ran and passed for that
#   exact SHA. A dry run posts nothing and claims nothing.
#
# USAGE
#   GITHUB_TOKEN=... scripts/verify-ferrisres.sh [options]
#
#   --sha <sha>          commit to verify (default: the PR head when --pr is
#                        given, otherwise HEAD)
#   --pr <number>        resolve the pull request's head SHA and verify it
#   --dry-run            print the test command and payload; post and run nothing
#   --test-cmd '<cmd>'   command to run instead of `cargo test --workspace --locked`
#   --repo-root <dir>    checkout to use (default: this script's parent)
#   --repo <owner/repo>  GitHub repository (default: shift/FerrisRes)
#   --context <name>     status context (default: frs/verify)
#   --log-dir <dir>      log directory (default: <repo-root>/target/verify/logs)
#   --transport <t>      `curl` (default) or `gh` for the status POST
#   --timeout <secs>     kill the suite after this many seconds (default: 7200)
#   --no-nix             run the command directly instead of through `nix develop`
#   -h, --help           show this help
#
# ENVIRONMENT
#   GITHUB_TOKEN         required; a token with `repo:status` (or `repo`).
#                        It is never printed, logged or put on a command line.
#   GITHUB_API_URL       API base (default: https://api.github.com)
#   VERIFY_TARGET_URL    target_url for the status (default: file://host<log>)
#   VERIFY_LOG_DIR       same as --log-dir
#   VERIFY_TIMEOUT       same as --timeout
#
# WHAT IS REFUSED
#   - a missing GITHUB_TOKEN (named, not echoed)
#   - a SHA that is not a commit in this repository
#   - a SHA that is not the tip of a branch advertised by `git ls-remote --heads
#     origin`, so a status can never be posted for code nobody has
#   - a successful run that reported zero tests (a green build is not evidence)
#
# EXIT
#   0 success posted (or dry run completed)
#   1 suite failed; failure posted
#   2 usage, environment or PR-resolution error; nothing posted
#   3 SHA refused as unknown or unpublished; nothing posted
#   4 the status POST itself failed
#   5 error state posted (suite could not be run, e.g. nix missing)
#
# The suite runs in a detached worktree when the requested SHA is not the
# current HEAD, so the status always describes the named commit rather than
# whatever happens to be checked out.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${VERIFY_REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
REPO_SLUG="${VERIFY_REPO:-shift/FerrisRes}"
CONTEXT="${VERIFY_CONTEXT:-frs/verify}"
API="${GITHUB_API_URL:-https://api.github.com}"
API="${API%/}"
TEST_CMD_OVERRIDE=""
SHA_ARG=""
PR_NUMBER=""
DRY_RUN=0
USE_NIX=1
TRANSPORT="${VERIFY_TRANSPORT:-curl}"
TIMEOUT_SECS="${VERIFY_TIMEOUT:-7200}"
LOG_DIR="${VERIFY_LOG_DIR:-}"
TARGET_URL_OVERRIDE="${VERIFY_TARGET_URL:-}"

usage() { sed -n '2,/^set -uo pipefail$/p' "${BASH_SOURCE[0]}" | sed '$d'; }
die() { printf 'verify-ferrisres: %s\n' "$*" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --sha) SHA_ARG="${2:?--sha needs a value}"; shift 2 ;;
    --pr) PR_NUMBER="${2:?--pr needs a number}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --test-cmd) TEST_CMD_OVERRIDE="${2:?--test-cmd needs a value}"; shift 2 ;;
    --repo-root) REPO_ROOT="${2:?--repo-root needs a directory}"; shift 2 ;;
    --repo) REPO_SLUG="${2:?--repo needs owner/repo}"; shift 2 ;;
    --context) CONTEXT="${2:?--context needs a value}"; shift 2 ;;
    --log-dir) LOG_DIR="${2:?--log-dir needs a directory}"; shift 2 ;;
    --transport) TRANSPORT="${2:?--transport needs curl or gh}"; shift 2 ;;
    --timeout) TIMEOUT_SECS="${2:?--timeout needs seconds}"; shift 2 ;;
    --no-nix) USE_NIX=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1 (try --help)" ;;
  esac
done

# ── preconditions ────────────────────────────────────────────────────────────
if [ -z "${GITHUB_TOKEN:-}" ]; then
  cat >&2 <<'EOF'
verify-ferrisres: GITHUB_TOKEN is not set; refusing to post.
verify-ferrisres: export a token with the `repo:status` scope for this run only.
verify-ferrisres: do not write it to a file or pass it on the command line.
EOF
  exit 2
fi

case "$REPO_SLUG" in
  */*) ;;
  *) die "--repo must be owner/repo, got '$REPO_SLUG'" ;;
esac
case "$CONTEXT" in
  "") die "--context must not be empty" ;;
esac
if [ -n "$PR_NUMBER" ] && [ -n "$SHA_ARG" ]; then
  die "--pr and --sha are mutually exclusive"
fi
case "$PR_NUMBER" in
  "") ;;
  *[!0-9]*) die "--pr needs a number, got '$PR_NUMBER'" ;;
esac
case "$TIMEOUT_SECS" in
  *[!0-9]*|"") die "--timeout needs a positive integer, got '$TIMEOUT_SECS'" ;;
esac
case "$TRANSPORT" in
  curl|gh) ;;
  *) die "--transport must be curl or gh, got '$TRANSPORT'" ;;
esac

command -v git >/dev/null 2>&1 || die "missing required tool: git"
command -v jq >/dev/null 2>&1 || die "missing required tool: jq"
if [ "$TRANSPORT" = "gh" ]; then
  command -v gh >/dev/null 2>&1 || die "missing required tool: gh (or use --transport curl)"
else
  command -v curl >/dev/null 2>&1 || die "missing required tool: curl (or use --transport gh)"
fi

REPO_ROOT="$(cd "$REPO_ROOT" 2>/dev/null && pwd)" || die "no such directory: $REPO_ROOT"
git -C "$REPO_ROOT" rev-parse --git-dir >/dev/null 2>&1 || die "not a git checkout: $REPO_ROOT"

# Private scratch space; never /tmp, so a stale token cannot be recovered from
# a shared directory. Removed by the trap even on error.
TMP_BASE="$REPO_ROOT/target/verify/tmp"
mkdir -p "$TMP_BASE" || die "cannot create $TMP_BASE"
TMP="$(umask 077 && mktemp -d "$TMP_BASE/run.XXXXXX")" || die "cannot create scratch directory"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT HUP INT TERM

AUTH_CONFIG="$TMP/curlrc"
TOKEN_ESCAPED="${GITHUB_TOKEN//\\/\\\\}"
TOKEN_ESCAPED="${TOKEN_ESCAPED//\"/\\\"}"
( umask 077; printf 'header = "Authorization: Bearer %s"\n' "$TOKEN_ESCAPED" > "$AUTH_CONFIG" ) \
  || die "cannot write the request header file"

github_get() { # url output-file
  curl --silent --show-error --fail \
    --config "$AUTH_CONFIG" \
    --header "Accept: application/vnd.github+json" \
    --header "X-GitHub-Api-Version: 2022-11-28" \
    --output "$2" "$1"
}

# ── resolve and validate the SHA ─────────────────────────────────────────────
if [ -n "$PR_NUMBER" ]; then
  PULL_JSON="$TMP/pull.json"
  if ! github_get "$API/repos/$REPO_SLUG/pulls/$PR_NUMBER" "$PULL_JSON"; then
    die "cannot resolve PR #$PR_NUMBER through the GitHub API"
  fi
  SHA_ARG="$(jq -r '.head.sha // empty' "$PULL_JSON" 2>/dev/null)"
  [ -n "$SHA_ARG" ] || die "PR #$PR_NUMBER returned no head SHA"
fi

[ -n "$SHA_ARG" ] || SHA_ARG="HEAD"

if ! SHA="$(git -C "$REPO_ROOT" rev-parse --verify --quiet "${SHA_ARG}^{commit}" 2>/dev/null)"; then
  printf 'verify-ferrisres: refusing %s: not a commit in %s\n' "$SHA_ARG" "$REPO_ROOT" >&2
  printf 'verify-ferrisres: no status was posted; fetch the commit first.\n' >&2
  exit 3
fi
case "$SHA" in
  *[!0-9a-f]*) die "git resolved '$SHA_ARG' to a non-hex SHA: $SHA" ;;
esac

REMOTE_HEADS="$TMP/remote-heads.txt"
if ! git -C "$REPO_ROOT" ls-remote --heads origin >"$REMOTE_HEADS" 2>"$TMP/ls-remote.err"; then
  printf 'verify-ferrisres: refusing %s: cannot list branches on origin\n' "$SHA" >&2
  printf 'verify-ferrisres: %s\n' "$(cat "$TMP/ls-remote.err")" >&2
  printf 'verify-ferrisres: a status for unpublished code would be a lie; nothing was posted.\n' >&2
  exit 3
fi
if ! awk -v sha="$SHA" '$1 == sha { found = 1 } END { exit !found }' "$REMOTE_HEADS"; then
  printf 'verify-ferrisres: refusing %s: not the tip of any branch on origin\n' "$SHA" >&2
  printf 'verify-ferrisres: push the commit (or fetch the branch) and retry; nothing was posted.\n' >&2
  exit 3
fi
BRANCH="$(awk -v sha="$SHA" '$1 == sha { sub("^refs/heads/", "", $2); print $2; exit }' "$REMOTE_HEADS")"

# ── choose the tree that will actually be tested ─────────────────────────────
HEAD_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD)"
RUN_DIR="$REPO_ROOT"
if [ "$HEAD_SHA" != "$SHA" ]; then
  RUN_DIR="$REPO_ROOT/target/verify/worktrees/$SHA"
  mkdir -p "$REPO_ROOT/target/verify/worktrees"
  existing="$(git -C "$RUN_DIR" rev-parse HEAD 2>/dev/null || true)"
  if [ "$existing" != "$SHA" ]; then
    if [ -e "$RUN_DIR" ]; then
      git -C "$REPO_ROOT" worktree remove --force "$RUN_DIR" >/dev/null 2>&1 || true
    fi
    if ! git -C "$REPO_ROOT" worktree add --detach --quiet "$RUN_DIR" "$SHA" >/dev/null 2>&1; then
      printf 'verify-ferrisres: cannot create a worktree for %s at %s\n' "$SHA" "$RUN_DIR" >&2
      printf 'verify-ferrisres: nothing was run and no status was posted.\n' >&2
      exit 2
    fi
  fi
fi

# ── the command and the log ──────────────────────────────────────────────────
TEST_CMD="${TEST_CMD_OVERRIDE:-cargo test --workspace --locked}"
[ -n "$TEST_CMD" ] || die "--test-cmd must not be empty"
if [ "$USE_NIX" = "1" ] && [ -f "$RUN_DIR/flake.nix" ]; then
  RUN_CMD=(nix develop --command bash -c "$TEST_CMD")
else
  RUN_CMD=(bash -c "$TEST_CMD")
fi

[ -n "$LOG_DIR" ] || LOG_DIR="$REPO_ROOT/target/verify/logs"
mkdir -p "$LOG_DIR" || die "cannot create log directory: $LOG_DIR"
LOG="$LOG_DIR/$SHA-ferrisres.log"

if [ -n "$TARGET_URL_OVERRIDE" ]; then
  TARGET_URL="$TARGET_URL_OVERRIDE"
else
  HOST="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo localhost)"
  TARGET_URL="file://$HOST$LOG"
fi

payload_json() { # state description
  jq -nc \
    --arg state "$1" \
    --arg context "$CONTEXT" \
    --arg description "$2" \
    --arg target_url "$TARGET_URL" \
    '{state:$state,context:$context,description:$description,target_url:$target_url}'
}

print_dry_run() {
  printf 'verify-ferrisres: DRY RUN; no suite will run and no status will be posted\n'
  printf '  sha:          %s\n' "$SHA"
  printf '  branch:       %s\n' "$BRANCH"
  printf '  repo:         %s\n' "$REPO_SLUG"
  printf '  context:      %s\n' "$CONTEXT"
  printf '  test command: %s\n' "$(printf '%q ' "${RUN_CMD[@]}")"
  printf '  test tree:    %s\n' "$RUN_DIR"
  printf '  log:          %s\n' "$LOG"
  printf '  status url:   %s/repos/%s/statuses/%s\n' "$API" "$REPO_SLUG" "$SHA"
  printf '  payload:      %s\n' "$(payload_json pending 'Dry run: suite not executed; no status posted')"
  printf 'verify-ferrisres: the real run replaces this payload with success, failure or error\n'
  printf 'verify-ferrisres: only after the suite for this SHA has run.\n'
}

if [ "$DRY_RUN" = "1" ]; then
  print_dry_run
  exit 0
fi

# ── post a status (never prints the token) ───────────────────────────────────
post_status() { # state description -> 0 on success, 4 on failure
  local state="$1" description="$2"
  local payload_file="$TMP/payload.json" response="$TMP/response.json" err="$TMP/post.err"

  description="$(printf '%s' "$description" | cut -c1-140)"
  payload_json "$state" "$description" >"$payload_file" || return 4

  printf 'verify-ferrisres: posting %s for %s (context %s)\n' "$state" "$SHA" "$CONTEXT"
  if [ "$TRANSPORT" = "gh" ]; then
    if ! GH_TOKEN="$GITHUB_TOKEN" gh api \
        --method POST "repos/$REPO_SLUG/statuses/$SHA" \
        --input "$payload_file" >"$response" 2>"$err"; then
      printf 'verify-ferrisres: gh refused the status post; nothing was published.\n' >&2
      sed -n '1,5p' "$err" >&2 2>/dev/null || true
      return 4
    fi
  else
    if ! curl --silent --show-error --fail \
        --config "$AUTH_CONFIG" \
        --request POST \
        --header "Accept: application/vnd.github+json" \
        --header "Content-Type: application/json" \
        --header "X-GitHub-Api-Version: 2022-11-28" \
        --data-binary "@$payload_file" \
        --output "$response" \
        "$API/repos/$REPO_SLUG/statuses/$SHA" 2>"$err"; then
      printf 'verify-ferrisres: the GitHub API refused the status post; nothing was published.\n' >&2
      sed -n '1,5p' "$err" >&2 2>/dev/null || true
      return 4
    fi
  fi

  local api_state
  api_state="$(jq -r '.state // empty' "$response" 2>/dev/null)"
  if [ -n "$api_state" ] && [ "$api_state" != "$state" ]; then
    printf 'verify-ferrisres: API returned state %s, expected %s; treating as a failed post.\n' \
      "$api_state" "$state" >&2
    return 4
  fi
  printf 'verify-ferrisres: posted %s for %s\n' "$state" "$SHA"
  printf 'verify-ferrisres: log: %s\n' "$LOG"
  return 0
}

finish() { # state description exit-code
  post_status "$1" "$2" || exit 4
  exit "$3"
}

# ── run the suite ────────────────────────────────────────────────────────────
if [ "$USE_NIX" = "1" ] && [ -f "$RUN_DIR/flake.nix" ] && ! command -v nix >/dev/null 2>&1; then
  : >"$LOG"
  printf 'verify-ferrisres: nix is not installed but flake.nix is present; suite not run\n' >&2
  finish error "nix not found; suite not run for this SHA" 5
fi

printf 'verify-ferrisres: sha %s (branch %s)\n' "$SHA" "$BRANCH"
printf 'verify-ferrisres: command %s\n' "$(printf '%q ' "${RUN_CMD[@]}")"
printf 'verify-ferrisres: log %s\n' "$LOG"

STARTED="$(date +%s)"
if command -v timeout >/dev/null 2>&1; then
  ( cd "$RUN_DIR" && timeout --signal=TERM --kill-after=30 "$TIMEOUT_SECS" "${RUN_CMD[@]}" ) \
    >"$LOG" 2>&1
else
  ( cd "$RUN_DIR" && "${RUN_CMD[@]}" ) >"$LOG" 2>&1
fi
RUN_RC=$?
ELAPSED=$(( $(date +%s) - STARTED ))

failing_test() {
  # Cargo prints one `test <name> ... FAILED` line per failed test; the last
  # one is the most useful single name for a 140-character description.
  sed -n 's/^test \(.*\) \.\.\. FAILED$/\1/p' "$LOG" | tail -n 1
}

last_error() {
  grep -E '^error(\[[A-Za-z0-9]+\])?:' "$LOG" 2>/dev/null | tail -n 1
}

passed_count() {
  sed -n 's/^test result: ok\. \([0-9][0-9]*\) passed.*/\1/p' "$LOG" | awk '{ n += $1 } END { print n + 0 }'
}

if [ "$RUN_RC" -eq 0 ]; then
  PASSED="$(passed_count)"
  if [ "$PASSED" -eq 0 ]; then
    printf 'verify-ferrisres: command passed but reported no tests; not posting success\n' >&2
    finish error "Command passed but ran no tests; not a verification" 5
  fi
  finish success "All tests passed ($PASSED passed, ${ELAPSED}s)" 0
fi

LAST_TEST="$(failing_test)"
if [ "$RUN_RC" -eq 124 ] || [ "$RUN_RC" -eq 137 ]; then
  if [ -n "$LAST_TEST" ]; then
    finish failure "Timed out after ${TIMEOUT_SECS}s: $LAST_TEST" 1
  fi
  finish failure "Timed out after ${TIMEOUT_SECS}s (exit $RUN_RC); see log" 1
fi

if [ -n "$LAST_TEST" ]; then
  finish failure "Failed: $LAST_TEST (exit $RUN_RC)" 1
fi

ERROR_LINE="$(last_error)"
if [ -n "$ERROR_LINE" ]; then
  finish failure "cargo test failed (exit $RUN_RC): $ERROR_LINE" 1
fi

finish failure "cargo test failed (exit $RUN_RC); see log" 1
