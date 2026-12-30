#!/usr/bin/env bash

python -m cs336_basics.train \
  --train-data data/tinystories/train.npy \
  --val-data data/tinystories/val.npy \
  --checkpoint-path checkpoints/a40_bf16_precision.pt \
  --run-dir runs/a40_bf16_precision \
  --device cuda:0 \
  --amp-dtype bf16 \
  --matmul-precision highest \
  --peak-tflops 149.7 \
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