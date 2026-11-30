#!/usr/bin/env bash
# Publish the `frs/verify` commit status from a verify.sh evidence record.
#
# WHY THIS EXISTS
#   This repository's Actions jobs cannot start (zero steps, no runners), so the
#   branch protection check has to be satisfied by evidence produced on the host
#   that actually ran the checks. The one rule that matters: a status is never
#   posted from memory or from a green compile. It is posted from
#   `target/verify/<sha>.json`, and a `success` status is refused unless that
#   file is a passing record for that exact SHA.
#
# USAGE
#   scripts/verify-status.sh <sha> [--repo owner/repo] [--context frs/verify]
#                                 [--evidence path] [--dry-run]
#
# EXIT
#   0 status posted (or would be, with --dry-run)
#   1 gh refused the request (missing auth, network, permissions)
#   2 no usable evidence record for that SHA
#   3 usage error
#
# The evidence record is read from <repo>/target/verify/<sha>.json by default.
# `target_url` is set only when the record is publishable: the file is committed
# at that SHA in a public repository (GitHub raw URL). Otherwise the status is
# posted without a link rather than pointing at a local path that no reviewer
# can open.

set -uo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$SCRIPT_ROOT"
CONTEXT="${VERIFY_CONTEXT:-frs/verify}"
REPO_SLUG=""
EVIDENCE=""
DRY_RUN=0

usage() { sed -n '2,30p' "${BASH_SOURCE[0]}"; }

if [ $# -lt 1 ]; then usage >&2; exit 3; fi
SHA="$1"; shift

while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO_SLUG="${2:?--repo needs owner/repo}"; shift 2 ;;
    --context) CONTEXT="${2:?--context needs a value}"; shift 2 ;;
    --evidence) EVIDENCE="${2:?--evidence needs a path}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "verify-status: unknown argument: $1" >&2; exit 3 ;;
  esac
done

case "$SHA" in
  *[!0-9a-f]*|"") echo "verify-status: not a lowercase hex SHA: $SHA" >&2; exit 3 ;;
esac

command -v jq >/dev/null 2>&1 || { echo "verify-status: missing jq" >&2; exit 3; }
command -v gh >/dev/null 2>&1 || { echo "verify-status: missing gh" >&2; exit 3; }

cd "$REPO_ROOT" || exit 3
[ -n "$REPO_SLUG" ] || REPO_SLUG="$(gh repo view --json nameWithOwner --jq .nameWithOwner 2>/dev/null || true)"
[ -n "$REPO_SLUG" ] || { echo "verify-status: cannot determine repo (use --repo owner/repo)" >&2; exit 3; }

[ -n "$EVIDENCE" ] || EVIDENCE="$REPO_ROOT/target/verify/$SHA.json"

if [ ! -f "$EVIDENCE" ]; then
  echo "verify-status: no evidence record at $EVIDENCE" >&2
  echo "verify-status: run scripts/verify.sh first; refusing to post any status without evidence." >&2
  exit 2
fi

RECORD_SHA="$(jq -r '.sha // ""' "$EVIDENCE" 2>/dev/null)"
if [ "$RECORD_SHA" != "$SHA" ]; then
  echo "verify-status: evidence is for '$RECORD_SHA', not '$SHA'; refusing." >&2
  exit 2
fi

RESULT="$(jq -r '.result // ""' "$EVIDENCE")"
FAILED="$(jq -r '[.checks[]? | select(.status=="fail") | .name] | join(", ")' "$EVIDENCE")"
case "$RESULT" in
  pass)
    if [ -n "$FAILED" ]; then
      echo "verify-status: record says pass but names failed checks ($FAILED); refusing." >&2
      exit 2
    fi
    STATE="success"
    DESCRIPTION="All checks passed ($(jq -r '[.checks[]? | select(.status!="skip")] | length' "$EVIDENCE") checks, $(jq -r '.duration_seconds // 0' "$EVIDENCE")s)"
    ;;
  fail)
    STATE="failure"
    DESCRIPTION="Checks failed: ${FAILED:-see evidence}"
    ;;
  *)
    echo "verify-status: evidence has no usable result field; refusing." >&2
    exit 2
    ;;
esac

# Status descriptions are capped at 140 characters by the API.
DESCRIPTION="$(printf '%s' "$DESCRIPTION" | cut -c1-140)"

TARGET_URL=""
# Publishable means a reviewer can open it without credentials: the record must
# be tracked at this exact SHA and the repository must be public.
if git cat-file -e "$SHA:target/verify/$SHA.json" 2>/dev/null; then
  PRIVATE="$(gh api "repos/$REPO_SLUG" --jq '.private' 2>/dev/null || echo true)"
  if [ "$PRIVATE" = "false" ]; then
    TARGET_URL="https://raw.githubusercontent.com/$REPO_SLUG/$SHA/target/verify/$SHA.json"
  fi
fi

if [ "$DRY_RUN" = "1" ]; then
  jq -n --arg state "$STATE" --arg context "$CONTEXT" --arg description "$DESCRIPTION" \
    --arg target_url "$TARGET_URL" --arg sha "$SHA" --arg repo "$REPO_SLUG" \
    '{dry_run:true,repo:$repo,sha:$sha,state:$state,context:$context,description:$description,target_url:$target_url}'
  exit 0
fi

ARGS=(--method POST "repos/$REPO_SLUG/statuses/$SHA"
      -f "state=$STATE" -f "context=$CONTEXT" -f "description=$DESCRIPTION")
if [ -n "$TARGET_URL" ]; then
  ARGS+=(-f "target_url=$TARGET_URL")
fi

printf 'verify-status: posting %s for %s (%s)\n' "$STATE" "$SHA" "$CONTEXT"
if ! OUT="$(gh api "${ARGS[@]}" --jq '{id,state,context,description,target_url,created_at}')"; then
  echo "verify-status: gh api refused the status post; nothing was published." >&2
  exit 1
fi
printf '%s\n' "$OUT"
