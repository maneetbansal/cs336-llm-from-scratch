#!/usr/bin/env bash

for B in 4 16 64 128 256 512 1024; do
  python -m cs336_basics.train \
    --train-data data/tinystories/train.npy \
    --val-data data/tinystories/val.npy \
    --checkpoint-path checkpoints/a40_fp32_b${B}.pt \
    --run-dir runs/a40_fp32_b${B} \
    --device cuda:0 \
    --peak-tflops 37.4 \
    --vocab-size 10000 \
    --context-length 64 \
    --d-model 128 \
    --num-layers 2 \
    --num-heads 4 \
    --d-ff 384 \
    --batch-size "$B" \
    --max-iterations 200 \
    --max-lr 0.001 \
    --min-lr 0.0001 \
    --warmup-iterations 10 \
    --decay-iterations 200 \
    --log-every 20 \
    --eval-every 200 \
    --checkpoint-every 200
done