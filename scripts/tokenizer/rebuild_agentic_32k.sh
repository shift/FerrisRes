#!/usr/bin/env bash
# Rebuild the 0.2.0 agentic tokenizer (32k vocabulary, 33 frozen specials).
#
# Recipe (idempotent):
#   1. Train a byte-level BPE tokenizer on an agentic corpus with
#      `ferrisres tokenizer train --vocab 32768`.
#   2. Verify the produced `special_tokens.json` contains all 33 frozen
#      specials, including the agentic-loop and tool-call markers.
#
# Usage:
#   scripts/tokenizer/rebuild_agentic_32k.sh --corpus <dir-or-file> --out <dir> [options]
#
# Options:
#   --corpus PATH     Agentic training corpus (directory or single file). Required.
#   --out PATH        Output directory for tokenizer artefacts. Required.
#   --licence NAME    Licence recorded for unmatched files (default: unspecified).
#   --bin PATH        ferrisres binary to invoke (default: ferrisres, or $FERRISRES_BIN).
#   --force           Re-run into a non-empty --out, replacing only the generated
#                     artefacts (tokenizer.json, special_tokens.json,
#                     sample-manifest.jsonl, SHA256SUMS). The rest of the
#                     directory is left untouched.
#
# Nothing is downloaded; the corpus must already exist locally.

set -euo pipefail

REQUIRED_SPECIALS=(
  "<plan>"
  "<step>"
  "<reasoning>"
  "<done>"
  "<delegate>"
  "<quarantine>"
  "<withhold>"
  "<concept>"
  "<tool_call>"
  "</tool_call>"
)

EXPECTED_SPECIAL_COUNT=33
VOCAB_SIZE=32768

usage() {
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

die() {
  echo "error: $*" >&2
  exit 1
}

corpus=""
out=""
licence="unspecified"
bin="${FERRISRES_BIN:-ferrisres}"
force=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --corpus)
      [[ $# -ge 2 ]] || die "--corpus requires a value"
      corpus="$2"
      shift 2
      ;;
    --out)
      [[ $# -ge 2 ]] || die "--out requires a value"
      out="$2"
      shift 2
      ;;
    --licence)
      [[ $# -ge 2 ]] || die "--licence requires a value"
      licence="$2"
      shift 2
      ;;
    --bin)
      [[ $# -ge 2 ]] || die "--bin requires a value"
      bin="$2"
      shift 2
      ;;
    --force)
      force=1
      shift
      ;;
    -h|--help)
      usage 0
      ;;
    *)
      die "unknown argument: $1 (try --help)"
      ;;
  esac
done

[[ -n "$corpus" ]] || die "--corpus is required"
[[ -n "$out" ]] || die "--out is required"

if [[ ! -e "$corpus" ]]; then
  die "corpus not found: $corpus (nothing is downloaded; provide a local path)"
fi

if ! command -v "$bin" >/dev/null 2>&1; then
  die "ferrisres binary not found: $bin (build it or pass --bin /path/to/ferrisres)"
fi

generated=(
  "tokenizer.json"
  "special_tokens.json"
  "sample-manifest.jsonl"
  "SHA256SUMS"
)

if [[ -d "$out" ]] && [[ -n "$(ls -A "$out" 2>/dev/null || true)" ]]; then
  if [[ $force -eq 1 ]]; then
    for name in "${generated[@]}"; do
      rm -f "$out/$name"
    done
  else
    die "output directory is not empty: $out (pass --force to replace generated artefacts)"
  fi
elif [[ -e "$out" ]] && [[ ! -d "$out" ]]; then
  die "output path exists and is not a directory: $out"
fi

mkdir -p "$out"

echo "==> training tokenizer: vocab=$VOCAB_SIZE corpus=$corpus out=$out"
"$bin" tokenizer train \
  --corpus "$corpus" \
  --vocab "$VOCAB_SIZE" \
  --out "$out" \
  --licence "$licence"

specials="$out/special_tokens.json"
[[ -f "$specials" ]] || die "expected $specials was not produced"

echo "==> verifying $specials"
failed=0

for token in "${REQUIRED_SPECIALS[@]}"; do
  if grep -Fq "\"$token\"" "$specials"; then
    echo "  ok   $token"
  else
    echo "  MISS $token" >&2
    failed=1
  fi
done

if command -v python3 >/dev/null 2>&1; then
  if python3 - "$specials" "$EXPECTED_SPECIAL_COUNT" <<'PY'
import json
import sys

path, expected = sys.argv[1], int(sys.argv[2])
with open(path, encoding="utf-8") as handle:
    data = json.load(handle)
if not isinstance(data, dict):
    print(f"  FAIL {path} is not a JSON object", file=sys.stderr)
    raise SystemExit(1)
if len(data) != expected:
    print(
        f"  FAIL expected {expected} specials, found {len(data)}",
        file=sys.stderr,
    )
    raise SystemExit(1)
print(f"  ok   {len(data)} specials present")
PY
  then
    :
  else
    failed=1
  fi
else
  count=$(grep -Ec '^\s*"[^"]+":' "$specials" || true)
  if [[ "$count" -ne "$EXPECTED_SPECIAL_COUNT" ]]; then
    echo "  FAIL expected $EXPECTED_SPECIAL_COUNT specials, found $count" >&2
    failed=1
  else
    echo "  ok   $count specials present"
  fi
fi

if [[ $failed -ne 0 ]]; then
  echo "FAIL: tokenizer artefacts at $out are missing required specials" >&2
  exit 1
fi

echo "PASS: $out contains tokenizer.json with all $EXPECTED_SPECIAL_COUNT frozen specials"
