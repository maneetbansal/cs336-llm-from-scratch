#!/usr/bin/env bash

for L in 4 8; do
  python -m cs336_basics.train \
    --train-data data/tinystories/train.npy \
    --val-data data/tinystories/val.npy \
    --checkpoint-path checkpoints/a40_fp32_d512_l${L}.pt \
    --run-dir runs/a40_fp32_d512_l${L} \
    --device cuda:0 \
    --peak-tflops 37.4 \
    --vocab-size 10000 \
    --context-length 64 \
    --d-model 512 \
    --num-layers "$L" \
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