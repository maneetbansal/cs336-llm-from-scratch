#!/usr/bin/env bash
set -e

python -m cs336_basics.train \
  --train-data data/tinystories/train.npy \
  --val-data data/tinystories/val.npy \
  --checkpoint-path checkpoints/profile_bf16_t64.pt \
  --run-dir runs/profile_bf16_t64 \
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
  --max-iterations 20 \
  --profile

# ===== Long Context =====
python -m cs336_basics.train \
  --train-data data/tinystories/train.npy \
  --val-data data/tinystories/val.npy \
  --checkpoint-path checkpoints/profile_bf16_t1024.pt \
  --run-dir runs/profile_bf16_t1024 \
  --device cuda:0 \
  --amp-dtype bf16 \
  --matmul-precision highest \
  --peak-tflops 149.7 \
  --vocab-size 10000 \
  --context-length 1024 \
  --d-model 512 \
  --num-layers 2 \
  --num-heads 16 \
  --d-ff 1536 \
  --batch-size 16 \
  --max-iterations 20 \
  --profile