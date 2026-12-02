#!/usr/bin/env bash
# One-command T4 benchmark for the GPU training kernels.
#
# WHY THIS EXISTS
#   The 111M step's cost is measured work, not a projection. This runs the real
#   Small shape (hidden 768, 8 stored layers, 1 KV head, head_dim 48,
#   intermediate 2048, vocab 32768, tied head, 2 visits, 2 experts) for a fixed
#   number of steps and prints per-phase wall times, so the first thing a fresh
#   GPU run does is verification rather than discovery.
#
# USAGE
#   scripts/bench-gpu-kernels.sh [--steps N] [--warmup N] [--seq N] [--json PATH]
#
#   Kernel attribution instead of per-phase wall time:
#     FERRISRES_KERNEL_PROFILE=1 scripts/bench-gpu-kernels.sh --steps 1 --warmup 0
#
# EXIT
#   0 benchmark completed (the JSON summary path is printed)
#   1 the benchmark failed; the adapter or the build is named in the output
#
# The numbers are relative to the adapter that ran them. A run on a T4 is not
# comparable to a run on the local Intel HD 530 and neither is a substitute for
# the other.

set -euo pipefail

steps="${FERRISRES_BENCH_STEPS:-10}"
warmup="${FERRISRES_BENCH_WARMUP:-2}"
seq="${FERRISRES_BENCH_SEQ:-1024}"
json="${FERRISRES_BENCH_JSON:-gpu_bench.json}"

while [ $# -gt 0 ]; do
    case "$1" in
        --steps) steps="$2"; shift 2 ;;
        --warmup) warmup="$2"; shift 2 ;;
        --seq) seq="$2"; shift 2 ;;
        --json) json="$2"; shift 2 ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 3 ;;
    esac
done

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

echo "== GPU training kernel benchmark =="
echo "steps=$steps warmup=$warmup seq=$seq json=$json"
echo "kernel profile: ${FERRISRES_KERNEL_PROFILE:-off}"

FERRISRES_BENCH_STEPS="$steps" \
FERRISRES_BENCH_WARMUP="$warmup" \
FERRISRES_BENCH_SEQ="$seq" \
FERRISRES_BENCH_JSON="$json" \
    cargo run --release --example gpu_train_bench

echo
echo "== JSON summary =="
cat "$json"
echo
