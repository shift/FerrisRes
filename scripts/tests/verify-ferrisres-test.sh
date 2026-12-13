#!/usr/bin/env bash
# Offline tests for scripts/verify-ferrisres.sh.
#
# Every network tool is replaced by a fake on PATH: `nix`, `curl` and `gh`.
# The repository's origin is a local bare repository, so `git ls-remote` also
# stays on disk. No test reaches the network, and no token is real.
#
# Run: bash scripts/tests/verify-ferrisres-test.sh
# Exit: 0 every case passed, 1 one or more cases failed.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SCRIPT="$ROOT/scripts/verify-ferrisres.sh"

[ -x "$SCRIPT" ] || [ -f "$SCRIPT" ] || { echo "missing $SCRIPT" >&2; exit 1; }
command -v jq >/dev/null 2>&1 || { echo "tests: jq is required" >&2; exit 1; }

WORK_BASE="$ROOT/target/verify-tests"
mkdir -p "$WORK_BASE"
WORK="$(mktemp -d "$WORK_BASE/run.XXXXXX")" || exit 1
trap 'rm -rf "$WORK"' EXIT HUP INT TERM

BIN="$WORK/bin"
mkdir -p "$BIN"

# ── fake tools ───────────────────────────────────────────────────────────────
cat > "$BIN/nix" <<'FAKE'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${NIX_LOG:-/dev/null}"
[ "${1:-}" = "develop" ] || { echo "fake nix: expected 'develop', got '$*'" >&2; exit 90; }
shift
[ "${1:-}" = "--command" ] || { echo "fake nix: expected --command" >&2; exit 90; }
shift
[ "${1:-}" = "bash" ] || { echo "fake nix: expected bash" >&2; exit 90; }
shift
[ "${1:-}" = "-c" ] || { echo "fake nix: expected -c" >&2; exit 90; }
shift
exec bash -c "$1"
FAKE

cat > "$BIN/curl" <<'FAKE'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${CURL_LOG:-/dev/null}"

url="${!#}"
method="GET"
data=""
out=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --request) method="${args[$((i + 1))]}" ;;
    --data-binary) data="${args[$((i + 1))]}" ;;
    --output) out="${args[$((i + 1))]}" ;;
  esac
done

if [[ "$url" == */pulls/* ]]; then
  body="$(jq -nc --arg sha "${CURL_PULLS_SHA:-}" '{head:{sha:$sha}}')"
elif [[ "$url" == */statuses/* && "$method" = "POST" ]]; then
  data="${data#@}"
  [ -f "$data" ] || { echo "fake curl: payload missing: $data" >&2; exit 91; }
  cp "$data" "${CURL_BODY:-/dev/null}"
  body="$(jq -c '{id:1,state:.state,context:.context}' "$data")"
else
  echo "fake curl: unexpected $method $url" >&2
  exit 91
fi

if [ -n "$out" ]; then
  printf '%s\n' "$body" > "$out"
else
  printf '%s\n' "$body"
fi
FAKE

cat > "$BIN/gh" <<'FAKE'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${GH_LOG:-/dev/null}"
[ "${1:-}" = "api" ] || { echo "fake gh: expected api" >&2; exit 92; }
shift
input=""
out=""
while [ $# -gt 0 ]; do
  case "$1" in
    --method) shift 2 ;;
    --input) input="${2:?}"; shift 2 ;;
    --jq) shift 2 ;;
    --output) out="${2:?}"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "$input" ] && [ -f "$input" ] || { echo "fake gh: missing --input payload" >&2; exit 93; }
cp "$input" "${GH_BODY:-/dev/null}"
body="$(jq -c '{id:1,state:.state}' "$input")"
if [ -n "$out" ]; then
  printf '%s\n' "$body" > "$out"
else
  printf '%s\n' "$body"
fi
FAKE

chmod +x "$BIN/nix" "$BIN/curl" "$BIN/gh"

# ── fixtures ─────────────────────────────────────────────────────────────────
cat > "$WORK/test-success.sh" <<'FIXTURE'
#!/usr/bin/env bash
cat <<'OUT'
running 2 tests
test alpha_ok ... ok
test beta_ok ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
OUT
exit 0
FIXTURE

cat > "$WORK/test-failure.sh" <<'FIXTURE'
#!/usr/bin/env bash
cat <<'OUT'
running 2 tests
test module::first_failure ... FAILED
test module::second_failure ... FAILED

failures:

---- module::first_failure stdout ----
thread 'module::first_failure' panicked

---- module::second_failure stdout ----
thread 'module::second_failure' panicked

failures:
    module::first_failure
    module::second_failure

test result: FAILED. 0 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out
OUT
exit 101
FIXTURE

cat > "$WORK/test-prints-head.sh" <<'FIXTURE'
#!/usr/bin/env bash
printf 'tree=%s\n' "$(git rev-parse HEAD)"
printf 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n'
exit 0
FIXTURE

setup_repo() { # name
  local name="$1"
  REPO="$WORK/$name"
  BARE="$WORK/$name.git"
  git init -q --bare "$BARE" || return 1
  git init -q -b main "$REPO" || return 1
  git -C "$REPO" config user.email "test@example.invalid"
  git -C "$REPO" config user.name "verify test"
  printf 'base\n' > "$REPO/README.md"
  printf '{}\n' > "$REPO/flake.nix"
  git -C "$REPO" add README.md flake.nix
  git -C "$REPO" commit -q -m base || return 1
  git -C "$REPO" remote add origin "$BARE"
  git -C "$REPO" push -q -u origin main || return 1
  SHA="$(git -C "$REPO" rev-parse HEAD)"
}

CASE_N=0
CHECKS=0
FAILURES=0
CASE_DIR=""
CURL_LOG=""
CURL_BODY=""
NIX_LOG=""
GH_LOG=""
GH_BODY=""
PR_SHA=""
TOKEN="dummy-token-for-tests"

begin_case() { # name
  CASE_N=$((CASE_N + 1))
  CASE_NAME="$1"
  CASE_DIR="$WORK/case$CASE_N"
  mkdir -p "$CASE_DIR"
  CURL_LOG="$CASE_DIR/curl.log"
  CURL_BODY="$CASE_DIR/status-payload.json"
  NIX_LOG="$CASE_DIR/nix.log"
  GH_LOG="$CASE_DIR/gh.log"
  GH_BODY="$CASE_DIR/gh-payload.json"
  PR_SHA=""
  TOKEN="dummy-token-for-tests"
}

invoke() { # args...
  env PATH="$BIN:$PATH" \
    GITHUB_TOKEN="$TOKEN" \
    GITHUB_API_URL="http://api.invalid" \
    CURL_LOG="$CURL_LOG" \
    CURL_BODY="$CURL_BODY" \
    CURL_PULLS_SHA="$PR_SHA" \
    NIX_LOG="$NIX_LOG" \
    GH_LOG="$GH_LOG" \
    GH_BODY="$GH_BODY" \
    "$SCRIPT" --repo-root "$REPO" "$@" \
    >"$CASE_DIR/out" 2>"$CASE_DIR/err"
}

check() { # description command...
  local description="$1"
  shift
  CHECKS=$((CHECKS + 1))
  if "$@"; then
    printf 'ok %d - %s\n' "$CASE_N" "$description"
  else
    FAILURES=$((FAILURES + 1))
    printf 'not ok %d - %s\n' "$CASE_N" "$description"
    printf '#   case: %s\n' "$CASE_NAME"
    printf '#   command: %s\n' "$*"
    sed 's/^/#   out: /' "$CASE_DIR/out" 2>/dev/null | head -20
    sed 's/^/#   err: /' "$CASE_DIR/err" 2>/dev/null | head -20
  fi
}

rc_is() { [ "$RC" -eq "$1" ]; }
out_has() { grep -Fq -- "$1" "$CASE_DIR/out"; }
err_has() { grep -Fq -- "$1" "$CASE_DIR/err"; }
payload_is() { jq -e --arg expected "$1" '.state == $expected' "$CURL_BODY" >/dev/null 2>&1; }
payload_field_is() { jq -e --arg field "$1" --arg expected "$2" '.[$field] == $expected' "$CURL_BODY" >/dev/null 2>&1; }
payload_has() { jq -e --arg field "$1" --arg expected "$2" '.[$field] | contains($expected)' "$CURL_BODY" >/dev/null 2>&1; }
no_curl() { [ ! -e "$CURL_LOG" ]; }
no_nix() { [ ! -e "$NIX_LOG" ]; }
log_has() { grep -Fq -- "$2" "$REPO/target/verify/logs/$1-ferrisres.log"; }
token_not_leaked() {
  ! grep -RIl "dummy-token-for-tests" "$CASE_DIR" "$REPO/target/verify" 2>/dev/null | grep -q .
}

post_started() { grep -Fq "/statuses/" "$CURL_LOG" 2>/dev/null; }

# ── 1. success path ──────────────────────────────────────────────────────────
begin_case "success posts success"
setup_repo success
TOKEN="dummy-token-for-tests"
invoke --sha "$SHA" --test-cmd "sh $WORK/test-success.sh"
RC=$?
check "exit code is 0" rc_is 0
check "a status was POSTed for the SHA" post_started
check "payload state is success" payload_is success
check "payload context is frs/verify" payload_field_is context "frs/verify"
check "description reports the passed count" payload_has description "2 passed"
check "target_url is present" jq -e '.target_url | startswith("file://")' "$CURL_BODY" >/dev/null 2>&1
check "the suite ran through nix develop" grep -Fq "develop --command bash -c" "$NIX_LOG"
check "the override command was the one run" out_has "test-success.sh"
check "the log exists and is non-empty" log_has "$SHA" "test result: ok"
check "the token is not leaked" token_not_leaked
check "the output prints the posted state" out_has "posted success"

# ── 2. failure path names the last failing test ──────────────────────────────
begin_case "failure names the last failing test"
setup_repo failure
invoke --sha "$SHA" --test-cmd "sh $WORK/test-failure.sh"
RC=$?
check "exit code is 1" rc_is 1
check "a failure status was POSTed" payload_is failure
check "description names the last failing test" payload_has description "module::second_failure"
check "description does not name the first failure" \
  bash -c "! jq -r .description '$CURL_BODY' | grep -Fq module::first_failure"
check "the failure log is kept" log_has "$SHA" "module::second_failure"
check "the token is not leaked" token_not_leaked

# ── 3. missing token ─────────────────────────────────────────────────────────
begin_case "missing token is refused by name"
setup_repo no_token
TOKEN=""
invoke --sha "$SHA" --test-cmd "sh $WORK/test-success.sh"
RC=$?
check "exit code is 2" rc_is 2
check "stderr names GITHUB_TOKEN" err_has "GITHUB_TOKEN"
check "no status request was made" no_curl
check "the suite was not run" no_nix

# ── 4. unknown SHA ───────────────────────────────────────────────────────────
begin_case "unknown SHA is refused"
setup_repo unknown
invoke --sha "0123456789abcdef0123456789abcdef01234567" --test-cmd "sh $WORK/test-success.sh"
RC=$?
check "exit code is 3" rc_is 3
check "stderr says it is not a commit" err_has "not a commit"
check "no status request was made" no_curl
check "the suite was not run" no_nix

# ── 5. commit exists but is not a pushed branch tip ──────────────────────────
begin_case "unpublished commit is refused"
setup_repo unpushed
printf 'local only\n' > "$REPO/local.txt"
git -C "$REPO" add local.txt
git -C "$REPO" commit -q -m "not pushed"
UNPUSHED="$(git -C "$REPO" rev-parse HEAD)"
invoke --sha "$UNPUSHED" --test-cmd "sh $WORK/test-success.sh"
RC=$?
check "exit code is 3" rc_is 3
check "stderr says it is not a branch tip" err_has "not the tip of any branch"
check "no status request was made" no_curl
check "the suite was not run" no_nix

# ── 6. dry run ───────────────────────────────────────────────────────────────
begin_case "dry run prints the payload and posts nothing"
setup_repo dry_run
invoke --sha "$SHA" --dry-run
RC=$?
check "exit code is 0" rc_is 0
check "output says DRY RUN" out_has "DRY RUN"
check "output prints the nix wrapper" out_has "nix develop --command bash -c"
check "output prints the default test command" out_has "--workspace"
check "the default command keeps --locked" out_has "--locked"
check "output prints the status URL" out_has "/statuses/$SHA"
check "output prints the payload" out_has '"context":"frs/verify"'
check "payload state is a non-success placeholder" out_has '"state":"pending"'
check "no status request was made" no_curl
check "the suite was not run" no_nix

# ── 7. --pr resolves the head SHA ────────────────────────────────────────────
begin_case "--pr resolves the head SHA"
setup_repo pull
PR_SHA="$SHA"
invoke --pr 42 --test-cmd "sh $WORK/test-success.sh"
RC=$?
check "exit code is 0" rc_is 0
check "the pull request was resolved" grep -Fq "/pulls/42" "$CURL_LOG"
check "the status used the resolved SHA" grep -Fq "/statuses/$SHA" "$CURL_LOG"
check "payload state is success" payload_is success

# ── 8. gh transport ──────────────────────────────────────────────────────────
begin_case "gh transport posts the same payload"
setup_repo gh_transport
invoke --sha "$SHA" --transport gh --test-cmd "sh $WORK/test-success.sh"
RC=$?
check "exit code is 0" rc_is 0
check "gh was used" [ -f "$GH_LOG" ]
check "no curl POST was made" no_curl
check "gh payload state is success" jq -e '.state == "success"' "$GH_BODY" >/dev/null 2>&1
check "the token is not leaked" token_not_leaked

# ── 9. a command that runs no tests must not report success ──────────────────
begin_case "zero tests is an error, not a success"
setup_repo zero_tests
invoke --sha "$SHA" --test-cmd "true"
RC=$?
check "exit code is 5" rc_is 5
check "payload state is error" payload_is error
check "description says no tests ran" payload_has description "ran no tests"
check "no success was posted" bash -c "! jq -e '.state == \"success\"' '$CURL_BODY' >/dev/null"

# ── 10. a non-HEAD SHA is tested in a worktree of that SHA ──────────────────
begin_case "a non-HEAD SHA is tested at that SHA"
setup_repo other_sha
git -C "$REPO" checkout -q -b side
printf 'side\n' > "$REPO/side.txt"
git -C "$REPO" add side.txt
git -C "$REPO" commit -q -m side
SIDE_SHA="$(git -C "$REPO" rev-parse HEAD)"
git -C "$REPO" push -q origin side
git -C "$REPO" checkout -q main
invoke --sha "$SIDE_SHA" --test-cmd "sh $WORK/test-prints-head.sh"
RC=$?
check "exit code is 0" rc_is 0
check "the status is for the requested SHA" grep -Fq "/statuses/$SIDE_SHA" "$CURL_LOG"
check "the suite ran at the requested SHA, not HEAD" log_has "$SIDE_SHA" "tree=$SIDE_SHA"
check "HEAD was not the requested SHA" test "$(git -C "$REPO" rev-parse HEAD)" != "$SIDE_SHA"

# ── summary ──────────────────────────────────────────────────────────────────
printf '\n1..%d\n' "$CHECKS"
printf '# cases: %d, checks: %d, failures: %d\n' "$CASE_N" "$CHECKS" "$FAILURES"
[ "$FAILURES" -eq 0 ] || exit 1
exit 0
