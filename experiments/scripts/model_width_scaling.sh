#!/usr/bin/env bash

for D in 256 512; do
  python -m cs336_basics.train \
    --train-data data/tinystories/train.npy \
    --val-data data/tinystories/val.npy \
    --checkpoint-path checkpoints/a40_fp32_d${D}.pt \
    --run-dir runs/a40_fp32_d${D} \
    --device cuda:0 \
    --peak-tflops 37.4 \
    --vocab-size 10000 \
    --context-length 64 \
    --d-model "$D" \
    --num-layers 2 \
    --num-heads "$((D / 32))" \
    --d-ff "$((D * 3))" \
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