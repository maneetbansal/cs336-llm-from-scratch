#!/usr/bin/env bash

for PRECISION in highest high; do

  if [ "$PRECISION" = "highest" ]; then
    PEAK=37.4
    NAME=fp32
  else
    PEAK=74.8
    NAME=tf32
  fi

  python -m cs336_basics.train \
    --train-data data/tinystories/train.npy \
    --val-data data/tinystories/val.npy \
    --checkpoint-path checkpoints/a40_${NAME}_precision.pt \
    --run-dir runs/a40_${NAME}_precision \
    --device cuda:0 \
    --matmul-precision "$PRECISION" \
    --peak-tflops "$PEAK" \
    --vocab-size 10000 \
    --context-length 64 \
    --d-model 512 \
    --num-layers 2 \
    --num-heads 16 \
    --d-ff 1536 \
    --batch-size 256 \
    --max-iterations 200 \
    --max-lr 0.001 \
    --min-lr 0.0001 \
    --warmup-iterations 10 \
    --decay-iterations 200 \
    --log-every 20 \
    --eval-every 200 \
    --checkpoint-every 200
done
