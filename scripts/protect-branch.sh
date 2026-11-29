#!/usr/bin/env bash
# Make `frs/verify` the required status check on main, if the token can.
#
# WHY THIS EXISTS
#   A replacement check is only a merge gate if branch protection requires it.
#   This script performs the smallest possible PATCH: it replaces the required
#   status check context list and keeps `strict` true. Everything else in the
#   protection object (reviews, signatures, force-push rules) is left untouched.
#
#   When the API refuses, the script prints the exact command a repository admin
#   must run. It never reports success it did not get. A private repository on a
#   plan without branch protection returns 403 "Upgrade to GitHub Pro or make
#   this repository public" -- that is a plan/visibility limitation, not a
#   missing token scope, and no retry changes it.
#
# USAGE
#   scripts/protect-branch.sh [--repo owner/repo] [--branch main] [--context frs/verify]
#
# EXIT
#   0 protection now requires the context
#   1 the API refused or returned an unexpected result
#   2 usage/environment error

set -uo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTEXT="${VERIFY_CONTEXT:-frs/verify}"
BRANCH="main"
REPO_SLUG=""

while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO_SLUG="${2:?--repo needs owner/repo}"; shift 2 ;;
    --branch) BRANCH="${2:?--branch needs a name}"; shift 2 ;;
    --context) CONTEXT="${2:?--context needs a value}"; shift 2 ;;
    -h|--help) sed -n '2,22p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "protect-branch: unknown argument: $1" >&2; exit 2 ;;
  esac
done

command -v gh >/dev/null 2>&1 || { echo "protect-branch: missing gh" >&2; exit 2; }
[ -n "$REPO_SLUG" ] || REPO_SLUG="$(cd "$SCRIPT_ROOT" && gh repo view --json nameWithOwner --jq .nameWithOwner 2>/dev/null || true)"
[ -n "$REPO_SLUG" ] || { echo "protect-branch: cannot determine repo (use --repo)" >&2; exit 2; }

BODY="$(jq -nc --arg ctx "$CONTEXT" \
  '{required_status_checks:{strict:true,contexts:[$ctx]}}')"

print_human_command() {
  cat <<EOF

Not changed by this run. A repository admin can apply it with:

  gh api --method PATCH repos/$REPO_SLUG/branches/$BRANCH/protection \\
    --input - <<'JSON'
$BODY
JSON

Then confirm:

  gh api repos/$REPO_SLUG/branches/$BRANCH/protection \\
    --jq '.required_status_checks.contexts'

EOF
}

printf 'protect-branch: requiring %s on %s/%s\n' "$CONTEXT" "$REPO_SLUG" "$BRANCH"

ERR="$(mktemp)"
trap 'rm -f "$ERR"' EXIT

if ! OUT="$(gh api --method PATCH "repos/$REPO_SLUG/branches/$BRANCH/protection" \
      --input - <<<"$BODY" 2>"$ERR")"; then
  echo "protect-branch: API refused the change:" >&2
  sed 's/^/  /' "$ERR" >&2
  print_human_command
  exit 1
fi

# Read back rather than trusting the PATCH echo: the question is what the branch
# now requires, not what the request said.
ACTUAL="$(gh api "repos/$REPO_SLUG/branches/$BRANCH/protection" \
  --jq '.required_status_checks.contexts | join(",")' 2>/dev/null || true)"
STRICT="$(gh api "repos/$REPO_SLUG/branches/$BRANCH/protection" \
  --jq '.required_status_checks.strict' 2>/dev/null || true)"

if printf '%s' "$ACTUAL" | tr ',' '\n' | grep -qxF "$CONTEXT"; then
  printf 'protect-branch: verified contexts=[%s] strict=%s\n' "$ACTUAL" "$STRICT"
  exit 0
fi

echo "protect-branch: PATCH returned success but $CONTEXT is not in the required contexts ([$ACTUAL])." >&2
print_human_command
exit 1
