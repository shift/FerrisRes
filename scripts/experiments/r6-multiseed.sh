#!/run/current-system/sw/bin/bash
# Multi-seed R6 runner — anti-benchmaxing protocol requirement #1.
#
# Runs the three R6 arms for each seed in $SEEDS so a loop-scope "win" can be
# checked against seed spread, not a single leaderboard row:
#   A  whole-stack        (--visits 3)
#   B  static middle      (--loop-range 2..6 --visits 3)
#   C  contracting        (--loop-schedule 2..4@3,4..6@2 --visits 3)
#
# Arms run in parallel (one core each); seeds run sequentially. Loss curves land
# at /tmp/r6-s<seed>-<arm>.ckpt.loss_curve.csv; copy reviewed curves into
# artifacts/r6-cpu-proxy/ as arm-<arm>-seed<seed>.csv.
#
# Held-out val (requirement #2) is NOT covered until a disjoint val split exists:
# set VAL_DATA=/path/to/val.txt to also pass --val-data. See
# docs/research/experiment-robustness.md before reporting any win from this.
#
# Usage:  SEEDS="42 7 123" TOKENS=25000 ./scripts/experiments/r6-multiseed.sh
set -u
cd /home/shift/code/ferrisres

SEEDS="${SEEDS:-42 7 123}"
TOKENS="${TOKENS:-25000}"
VISITS=3
VAL_ARG=""
if [ -n "${VAL_DATA:-}" ]; then
  VAL_ARG="--val-data $VAL_DATA"
else
  echo "WARNING: VAL_DATA not set — running WITHOUT held-out validation (protocol req #2 unmet)." >&2
fi

COMMON="--data training_data.txt --data-format text \
  --tokenizer artifacts/frs-tokenizer-32k/0.1.0/tokenizer.json \
  --hidden-dim 256 --num-blocks 2 --block-size 4 --heads 4 --kv-heads 1 --head-dim 64 \
  --intermediate 1024 --tie-embeddings --seq-len 256 --batch-size 1 --learning-rate 3e-4 \
  --device cpu --log-every 10 --checkpoint-every 0 --visits $VISITS --tokens $TOKENS $VAL_ARG"

for SEED in $SEEDS; do
  echo "=== seed $SEED (tokens=$TOKENS) ==="
  ./target/release/ferrisres train $COMMON --seed "$SEED" \
    --output "/tmp/r6-s${SEED}-A.ckpt" > "/tmp/r6-s${SEED}-A.log" 2>&1 &
  ./target/release/ferrisres train $COMMON --seed "$SEED" --loop-range 2..6 \
    --output "/tmp/r6-s${SEED}-B.ckpt" > "/tmp/r6-s${SEED}-B.log" 2>&1 &
  ./target/release/ferrisres train $COMMON --seed "$SEED" --loop-schedule 2..4@3,4..6@2 \
    --output "/tmp/r6-s${SEED}-C.ckpt" > "/tmp/r6-s${SEED}-C.log" 2>&1 &
  wait
  echo "seed $SEED done"
done
echo "ALL DONE"