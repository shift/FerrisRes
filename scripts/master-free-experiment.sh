#!/usr/bin/env bash
# Reproduce the master-free ternary prototype comparison.
#
# Runs the same tiny CPU config, corpus, seed and step count through the three
# update rules and prints the final loss and storage summary for each. This is
# a research harness; the shipping default remains --ternary-update ste.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-/tmp/master-free-experiment}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-1}"
mkdir -p "$OUT"

# Deterministic byte-tokenizer corpus from tracked text (no external download).
cat "$ROOT/src/training/ternary.rs" \
    "$ROOT/docs/build-discipline.md" \
    "$ROOT/docs/build-performance.md" \
    "$ROOT/README.md" 2>/dev/null | head -c 48000 > "$OUT/corpus.txt"

cargo build --manifest-path "$ROOT/Cargo.toml" --release --bin ferrisres

run_arm() {
    local arm="$1"; shift
    local start end
    start=$(date +%s%N)
    "$ROOT/target/release/ferrisres" train \
        --hidden-dim 64 --num-blocks 2 --block-size 1 --visits 2 --experts 2 \
        --seq-len 128 --vocab 259 --epochs "$EPOCHS" --batch-size 1 \
        --learning-rate 0.001 --seed "$SEED" --log-every 25 \
        --checkpoint-every 0 --output "$OUT/$arm.bin" \
        --data "$OUT/corpus.txt" --precision ternary "$@" > "$OUT/$arm.log" 2>&1
    end=$(date +%s%N)
    echo "$arm wall_ms=$(( (end - start) / 1000000 ))"
    grep -oE "step [0-9]+/[0-9]+ loss=[0-9.]+" "$OUT/$arm.log" | tail -5
    grep -E "Training summary|master_free_storage" "$OUT/$arm.log" \
        | sed 's/\x1b\[[0-9;]*m//g' | tail -2
}

run_arm ste
run_arm discrete --ternary-update discrete
run_arm adapter --ternary-update adapter
