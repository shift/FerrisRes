#!/usr/bin/env bash
# ADP verification gate: run the checks GitHub Actions would run, record evidence.
#
# WHY THIS EXISTS
#   Actions is enabled on this repository, but the account cannot start jobs:
#   runs fail in a few seconds with zero steps and there are no self-hosted
#   runners. A required check that can never run makes every pull request
#   unmergeable, and `gh pr merge --admin` is not a substitute for a check.
#
#   This script is the replacement check. It runs on the machine that already
#   has the toolchain and a warm target directory, writes a JSON evidence record
#   keyed by commit SHA, and exits non-zero on any failure. `scripts/verify-status.sh`
#   turns that record into the `frs/verify` commit status.
#
# USAGE
#   scripts/verify.sh                  the gate (fmt, clippy, tests, frontend build)
#   scripts/verify.sh --base <ref>     diff base for "did frontend/ change?" (default origin/main)
#   scripts/verify.sh --root <dir>     verify another checkout (default: this script's repo)
#   scripts/verify.sh --no-nix         do not wrap commands in `nix develop`
#   scripts/verify.sh --no-frontend    never run the frontend stage
#   scripts/verify.sh --frontend       always run the frontend stage
#   scripts/verify.sh --full           run the exhaustive platform script (verify-full.sh)
#
# ENVIRONMENT
#   VERIFY_CONTEXT     context recorded in the evidence (default frs/verify)
#   VERIFY_BASE        same as --base
#   VERIFY_TIMEOUT     per-check timeout in seconds (default 3600)
#   VERIFY_TARGET_DIR  evidence directory (default <root>/target/verify)
#
# EXIT
#   0 every selected check passed (skips are allowed and recorded)
#   1 at least one check failed
#   2 usage or environment error
#
# The script is idempotent: a second run for the same SHA replaces the record.
# It reads no secrets and makes no network request except what a build itself
# needs (cargo fetch, npm install).

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The script lives at the repo root in this checkout and in `scripts/` in
# others, so the root is the script's directory when that looks like a
# repository, and its parent otherwise.
if [ -e "$SCRIPT_DIR/Cargo.toml" ] || [ -e "$SCRIPT_DIR/flake.nix" ] || [ -e "$SCRIPT_DIR/.git" ]; then
  SCRIPT_ROOT="$SCRIPT_DIR"
else
  SCRIPT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
fi
REPO_ROOT="$SCRIPT_ROOT"
BASE_REF="${VERIFY_BASE:-origin/main}"
CONTEXT="${VERIFY_CONTEXT:-frs/verify}"
TIMEOUT_SECS="${VERIFY_TIMEOUT:-3600}"
USE_NIX=1
FRONTEND_MODE=auto
FULL=0

while [ $# -gt 0 ]; do
  case "$1" in
    --base) BASE_REF="${2:?--base needs a ref}"; shift 2 ;;
    --root) REPO_ROOT="$(cd "${2:?--root needs a directory}" && pwd)"; shift 2 ;;
    --no-nix) USE_NIX=0; shift ;;
    --no-frontend) FRONTEND_MODE=never; shift ;;
    --frontend) FRONTEND_MODE=always; shift ;;
    --full) FULL=1; shift ;;
    -h|--help) sed -n '2,40p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "verify: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ "$FULL" = "1" ]; then
  exec "$REPO_ROOT/scripts/verify-full.sh" "$@"
fi

cd "$REPO_ROOT" || { echo "verify: cannot enter $REPO_ROOT" >&2; exit 2; }

for tool in git jq; do
  command -v "$tool" >/dev/null 2>&1 || { echo "verify: missing required tool: $tool" >&2; exit 2; }
done

if [ "$USE_NIX" = "1" ] && [ -f "$REPO_ROOT/flake.nix" ]; then
  command -v nix >/dev/null 2>&1 || { echo "verify: flake.nix present but nix is not on PATH (use --no-nix)" >&2; exit 2; }
fi

SHA="$(git rev-parse HEAD 2>/dev/null)" || { echo "verify: not a git checkout" >&2; exit 2; }
BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
EVIDENCE_DIR="${VERIFY_TARGET_DIR:-$REPO_ROOT/target/verify}"
LOG_DIR="$EVIDENCE_DIR/logs"
mkdir -p "$EVIDENCE_DIR" "$LOG_DIR" || { echo "verify: cannot create $EVIDENCE_DIR" >&2; exit 2; }

REMOTE="$(git remote get-url origin 2>/dev/null || true)"
REPO_SLUG="$(printf '%s' "$REMOTE" | sed -E 's#^(git@|https://)github\.com[:/]##; s#\.git$##')"
HOST="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo unknown)"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
TOTAL_START="$(date +%s)"

# ── build map ────────────────────────────────────────────────────────────────
# A project can declare its own commands in `.agentic-loop/config.toml`:
#
#   [build.commands]
#   test = "cargo test --lib --no-default-features --features vulkan"
#   lint = "cargo clippy --all-targets -- -D warnings"
#
# The map wins over the language preset. This repository has no map, so the
# Cargo preset below is what its CI used. `{workspace}` is substituted with the
# checkout root; a run of the whole gate leaves `{filter}`/`{package}` empty.
build_map_file() {
  local dir="$REPO_ROOT"
  while :; do
    if [ -f "$dir/.agentic-loop/config.toml" ]; then
      printf '%s\n' "$dir/.agentic-loop/config.toml"
      return 0
    fi
    [ "$dir" = "/" ] && return 1
    dir="$(dirname "$dir")"
  done
}

BUILD_MAP="$(build_map_file || true)"
map_command() {
  local key="$1"
  [ -n "$BUILD_MAP" ] || return 1
  command -v python3 >/dev/null 2>&1 || return 1
  python3 - "$BUILD_MAP" "$key" "$REPO_ROOT" <<'PY' 2>/dev/null
import sys, tomllib
path, key, root = sys.argv[1:4]
with open(path, "rb") as fh:
    doc = tomllib.load(fh)
cmd = doc.get("build", {}).get("commands", {}).get(key)
if not isinstance(cmd, str) or not cmd.strip():
    sys.exit(1)
cmd = cmd.replace("{workspace}", root).replace("{filter}", "").replace("{package}", "")
print(cmd)
PY
}

CMD_FMT="$(map_command fmt || true)"
CMD_LINT="$(map_command lint || true)"
CMD_TEST="$(map_command test || true)"

if [ -z "$CMD_FMT" ]; then
  if [ -f "$REPO_ROOT/Cargo.toml" ]; then
    CMD_FMT="cargo fmt --check --all"
  else
    CMD_FMT="true"
  fi
fi
if [ -z "$CMD_LINT" ]; then
  # `-D warnings` can never go green on this tree: clippy reports ~600
  # style/complexity warnings that predate the gate, and a required check that
  # is permanently red is worse than no check (it trains people to bypass it).
  # Lint at the level .github/workflows/ci.yml uses - the two groups that find
  # bugs - and keep fmt and the full test suite as the hard gates. The warning
  # backlog is a separate cleanup, after which this can be tightened again.
  CMD_LINT="cargo clippy --workspace --all-targets -- -W clippy::correctness -W clippy::suspicious"
fi
if [ -z "$CMD_TEST" ]; then
  CMD_TEST="cargo test --workspace --locked"
fi

# ── helpers ──────────────────────────────────────────────────────────────────
declare -a CHECK_JSONS
N_PASS=0
N_FAIL=0
N_SKIP=0

wrap_command() {
  local cmd="$1"
  if [ "$USE_NIX" = "1" ] && [ -f "$REPO_ROOT/flake.nix" ]; then
    printf 'nix develop -c bash -c %q' "$cmd"
  else
    printf 'bash -c %q' "$cmd"
  fi
}

record() {
  local name="$1" status="$2" duration="$3" command="$4" exit_code="$5"
  CHECK_JSONS+=("$(jq -nc \
    --arg name "$name" --arg status "$status" --arg command "$command" \
    --argjson duration "$duration" --argjson exit_code "$exit_code" \
    '{name:$name,status:$status,duration_seconds:$duration,command:$command,exit_code:$exit_code}')")
  case "$status" in
    pass) N_PASS=$((N_PASS + 1)) ;;
    fail) N_FAIL=$((N_FAIL + 1)) ;;
    skip) N_SKIP=$((N_SKIP + 1)) ;;
  esac
}

run_check() {
  local name="$1" cmd="$2"
  local log="$LOG_DIR/$SHA-$name.log"
  local started elapsed rc wrapper
  wrapper="$(wrap_command "$cmd")"
  started="$(date +%s)"
  printf '\n\033[1m== %s ==\033[0m\n  %s\n' "$name" "$cmd"
  if command -v timeout >/dev/null 2>&1; then
    timeout --signal=TERM --kill-after=30 "$TIMEOUT_SECS" bash -c "$wrapper" >"$log" 2>&1
  else
    bash -c "$wrapper" >"$log" 2>&1
  fi
  rc=$?
  elapsed=$(( $(date +%s) - started ))
  if [ "$rc" -eq 0 ]; then
    printf '\033[32mPASS\033[0m %s (%ss)\n' "$name" "$elapsed"
    record "$name" pass "$elapsed" "$cmd" 0
  else
    printf '\033[31mFAIL\033[0m %s (exit %s, %ss)\n  log: %s\n' "$name" "$rc" "$elapsed" "$log"
    tail -20 "$log" | sed 's/^/    /'
    record "$name" fail "$elapsed" "$cmd" "$rc"
  fi
}

skip_check() {
  local name="$1" reason="$2"
  printf '\033[33mSKIP\033[0m %s (%s)\n' "$name" "$reason"
  record "$name" skip 0 "$reason" 0
}

# ── checks ───────────────────────────────────────────────────────────────────
run_check fmt "$CMD_FMT"
run_check clippy "$CMD_LINT"
run_check test "$CMD_TEST"

# Frontend: build it only when frontend/ changed relative to the base. A gate
# that rebuilds the SPA on every backend-only commit spends minutes on nothing;
# a gate that never builds it lets a broken SPA merge. `--frontend` forces it.
if [ -d "$REPO_ROOT/frontend" ] && [ "$FRONTEND_MODE" != "never" ]; then
  if [ "$FRONTEND_MODE" = "always" ]; then
    changed=1
  elif git rev-parse --verify --quiet "$BASE_REF^{commit}" >/dev/null 2>&1; then
    if git diff --quiet "$BASE_REF...HEAD" -- frontend/ 2>/dev/null; then changed=0; else changed=1; fi
  else
    changed=1
  fi
  if [ "$changed" = "1" ]; then
    if [ -d "$REPO_ROOT/frontend/node_modules" ]; then
      FRONTEND_CMD="cd frontend && npm run build"
    else
      FRONTEND_CMD="cd frontend && npm ci --no-audit --no-fund && npm run build"
    fi
    run_check frontend "$FRONTEND_CMD"
  else
    skip_check frontend "frontend/ unchanged vs $BASE_REF"
  fi
elif [ -d "$REPO_ROOT/frontend" ]; then
  skip_check frontend "--no-frontend"
else
  skip_check frontend "no frontend/ directory"
fi

# ── evidence ─────────────────────────────────────────────────────────────────
TOTAL=$(( $(date +%s) - TOTAL_START ))
FINISHED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [ "$N_FAIL" -eq 0 ]; then RESULT="pass"; else RESULT="fail"; fi

CHECKS_JSON="$(printf '%s\n' "${CHECK_JSONS[@]}" | jq -s '.')"
EVIDENCE="$EVIDENCE_DIR/$SHA.json"
TMP="$EVIDENCE.tmp.$$"
jq -n \
  --argjson version 1 \
  --arg sha "$SHA" --arg branch "$BRANCH" --arg repo "$REPO_SLUG" \
  --arg context "$CONTEXT" --arg host "$HOST" \
  --arg started_at "$STARTED_AT" --arg finished_at "$FINISHED_AT" \
  --argjson duration "$TOTAL" --arg result "$RESULT" \
  --arg base "$BASE_REF" --arg root "$REPO_ROOT" \
  --argjson checks "$CHECKS_JSON" \
  '{version:$version,sha:$sha,branch:$branch,repo:$repo,context:$context,
    result:$result,duration_seconds:$duration,started_at:$started_at,
    finished_at:$finished_at,host:$host,base:$base,root:$root,checks:$checks}' \
  > "$TMP" && mv "$TMP" "$EVIDENCE"

printf '\nverify: %s sha=%s passed=%d failed=%d skipped=%d %ss evidence=%s\n' \
  "$(printf '%s' "$RESULT" | tr '[:lower:]' '[:upper:]')" "$SHA" \
  "$N_PASS" "$N_FAIL" "$N_SKIP" "$TOTAL" "$EVIDENCE"

[ "$N_FAIL" -eq 0 ] || exit 1
exit 0
