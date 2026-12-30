#!/usr/bin/env bash

set -e

for T in 64 1024; do

  B=$((16384 / T))

  for IMPL in baseline branchless foreach; do

    RUN="profile_bf16_clip_${IMPL}_t${T}"

    echo "Profiling: $RUN"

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
      --grad-clip-impl "$IMPL" \
      --seed 42 \
      --profile

  done

done