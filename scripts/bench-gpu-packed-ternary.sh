#!/usr/bin/env bash
# One-command T4 verification for the packed ternary training path.
#
# WHY THIS EXISTS
#   The packed forward/dA changes are measured work, not a projection. This
#   runs the documented Small shape twice on the same adapter: once with the
#   f32 baseline and once with packed ternary weights, then prints per-phase
#   wall times, the packed-versus-f32 memory table, and a JSON summary.
#
# USAGE
#   scripts/bench-gpu-packed-ternary.sh [--steps N] [--warmup N] [--seq N]
#                                      [--json PATH] [--only f32|ternary]
#
#   Kernel attribution instead of per-phase wall time:
#     FERRISRES_KERNEL_PROFILE=1 scripts/bench-gpu-packed-ternary.sh \
#       --steps 1 --warmup 0 --seq 1024 --only ternary
#
# EXIT
#   0 both runs completed
#   1 a run failed; the failing path and adapter are named in the output
#
# A run on a T4 is not comparable to the local Intel HD 530, and neither is a
# substitute for the other.

set -euo pipefail

steps="${FERRISRES_BENCH_STEPS:-10}"
warmup="${FERRISRES_BENCH_WARMUP:-2}"
seq="${FERRISRES_BENCH_SEQ:-1024}"
json="${FERRISRES_BENCH_JSON:-packed_ternary.json}"
only="both"

while [ $# -gt 0 ]; do
    case "$1" in
        --steps) steps="$2"; shift 2 ;;
        --warmup) warmup="$2"; shift 2 ;;
        --seq) seq="$2"; shift 2 ;;
        --json) json="$2"; shift 2 ;;
        --only) only="$2"; shift 2 ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 3 ;;
    esac
done

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

run_path() {
    local name="$1"
    local precision="$2"
    local packed="$3"
    local out_json="$4"
    echo
    echo "== $name =="
    echo "steps=$steps warmup=$warmup seq=$seq json=$out_json"
    FERRISRES_BENCH_PRECISION="$precision" \
    FERRISRES_BENCH_PACKED="$packed" \
    FERRISRES_BENCH_REFRESH_EVERY=1000 \
    FERRISRES_BENCH_STEPS="$steps" \
    FERRISRES_BENCH_WARMUP="$warmup" \
    FERRISRES_BENCH_SEQ="$seq" \
    FERRISRES_BENCH_JSON="$out_json" \
        cargo run --release --example gpu_train_bench
    echo
    echo "JSON summary ($name):"
    cat "$out_json"
    echo
}

if [ "$only" != "ternary" ]; then
    run_path "f32 baseline" "f32" "0" "${json%.json}-f32.json"
fi
if [ "$only" != "f32" ]; then
    run_path "packed ternary" "ternary" "1" "${json%.json}-ternary.json"
fi
