#!/usr/bin/env bash
# Train the six declared runs of the issue 213 exploration experiment, three at a time.
# Usage: train_all.sh OUT
# Run it again after an interruption: finished runs are left alone and the others continue
# from their last checkpoint.
set -euo pipefail
OUT=${1:?usage: train_all.sh OUT}
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
COMMON="--out $OUT --level L0_5_dual_resource --max-world-steps 500000 --recording-lane 0"
COMMON="$COMMON --checkpoint-interval 100 --on-interrupted resume --jobs 3"
mkdir -p "$OUT"
for SEED in 42 43 44; do
  echo "--arm control --seed $SEED --episodes 1000 --behaviour-decay declared"
  echo "--arm treatment --seed $SEED --episodes 100000 --behaviour-decay 0.9995"
done | xargs -P 3 -L 1 uv run --no-sync python scripts/teaching_quality_213/train_arm.py $COMMON
