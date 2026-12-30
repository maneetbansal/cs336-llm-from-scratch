#!/usr/bin/env bash

set -e

MODE="${1:-benchmark}"
T="${2:-64}"
B=$((16384 / T))

case "$MODE" in
  benchmark)
    EXTRA_ARGS=(
      --log-every 20
      --eval-every 200
      --checkpoint-every 200
    )
    PREFIX="a40_bf16"
    ;;
  profile)
    EXTRA_ARGS=(--profile)
    PREFIX="profile_bf16"
    ;;
  *)
    echo "Usage: $0 {benchmark|profile} {64|1024}"
    exit 1
    ;;
esac

for TRANSFER in baseline non_blocking pinned; do

  RUN="${PREFIX}_data_${TRANSFER}_t${T}"

  echo "Running: $RUN"

  python -m cs336_basics.train \
    --train-data data/tinystories/train.npy \
    --val-data data/tinystories/val.npy \
    --checkpoint-path checkpoints/${RUN}.pt \
    --run-dir runs/${RUN} \
    --device cuda:0 \
    --amp-dtype bf16 \
    --matmul-precision highest \
    --peak-tflops 149.7 \
    --vocab-size 10000 \
    --context-length "$T" \
    --d-model 512 \
    --num-layers 2 \
    --num-heads 16 \
    --d-ff 1536 \
    --batch-size "$B" \
    --max-iterations 200 \
    --max-lr 0.001 \
    --min-lr 0.0001 \
    --warmup-iterations 10 \
    --decay-iterations 200 \
    --grad-clip 1.0 \
    --grad-clip-impl branchless \
    --data-transfer-mode "$TRANSFER" \
    --seed 42 \
    "${EXTRA_ARGS[@]}"

done