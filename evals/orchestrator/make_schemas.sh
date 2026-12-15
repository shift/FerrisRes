#!/usr/bin/env bash
# Produce the --schemas JSON for score_gate.py from a built agentic-loop binary.
#
#   evals/orchestrator/make_schemas.sh .gate-work/capabilities.json
#   evals/orchestrator/make_schemas.sh out.json --bin /path/to/agentic-loop
#
# The binary is taken from --bin, then $AGENTIC_LOOP_BIN, then PATH.  The
# `capabilities --json` path is the store-free one, so it does not touch the
# embedded SurrealKV store or its LOCK.  It can take a couple of minutes: the
# binary verifies its licence and then probes the registry.
#
# The output is written atomically and only if it validates: a missing or empty
# tool list is an error, because a schema file with no tools would silently
# render every tool as {"type":"object"} and the score would look like a model
# failure.
set -euo pipefail

usage() {
  echo "usage: $0 OUT.json [--bin PATH]" >&2
  exit 2
}

out=""
bin=""
while [ $# -gt 0 ]; do
  case "$1" in
    --bin)
      [ $# -ge 2 ] || usage
      bin="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    *)
      [ -z "$out" ] || usage
      out="$1"
      shift
      ;;
  esac
done
[ -n "$out" ] || usage

bin="${bin:-${AGENTIC_LOOP_BIN:-agentic-loop}}"
if ! command -v "$bin" >/dev/null 2>&1 && [ ! -x "$bin" ]; then
  echo "make_schemas: binary not found: $bin (use --bin PATH or AGENTIC_LOOP_BIN)" >&2
  exit 1
fi

tmp="$(mktemp "${TMPDIR:-/tmp}/capabilities.XXXXXX.json")"
trap 'rm -f "$tmp"' EXIT

echo "make_schemas: running $bin capabilities --json" >&2
if ! "$bin" capabilities --json >"$tmp"; then
  echo "make_schemas: '$bin capabilities --json' failed" >&2
  exit 1
fi

python3 - "$tmp" <<'PY'
import json
import sys

path = sys.argv[1]
try:
    document = json.load(open(path, encoding="utf-8"))
except json.JSONDecodeError as error:
    raise SystemExit(f"make_schemas: output is not JSON: {error}")

tools = document.get("tools") if isinstance(document, dict) else None
if not isinstance(tools, list) or not tools:
    raise SystemExit("make_schemas: no tools in the capability report")
missing = [t for t in tools if not isinstance(t, dict) or not isinstance(t.get("name"), str)]
if missing:
    raise SystemExit(f"make_schemas: {len(missing)} tool entries have no name")

workflows = document.get("workflows") or []
print(
    f"make_schemas: {len(tools)} tool schema(s), {len(workflows)} workflow(s)",
    file=sys.stderr,
)
PY

mkdir -p "$(dirname "$out")"
chmod 644 "$tmp"
mv -f "$tmp" "$out"
trap - EXIT
echo "make_schemas: wrote $out" >&2
