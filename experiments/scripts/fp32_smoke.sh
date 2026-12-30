#!/usr/bin/env bash

python -m cs336_basics.train \
  --train-data data/tinystories/train.npy \
  --val-data data/tinystories/val.npy \
  --checkpoint-path checkpoints/a40_fp32_smoke.pt \
  --run-dir runs/a40_fp32_smoke \
  --device cuda:0 \
  --peak-tflops 37.4 \
  --vocab-size 10000 \
  --context-length 64 \
  --d-model 128 \
  --num-layers 2 \
  --num-heads 4 \
  --d-ff 384 \
  --batch-size 4 \
  --max-iterations 30 \
  --max-lr 0.001 \
  --min-lr 0.0001 \
  --warmup-iterations 5 \
  --decay-iterations 30 \
  --log-every 10 \
  --eval-every 15 \
  --checkpoint-every 30