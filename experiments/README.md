# Transformer training experiments

## 1. TinyStories smoke test on an NVIDIA A40

Can the trainer complete a short FP32 run on CUDA, evaluate the model, and
record throughput and peak memory? This first run used a small workload to
check the training pipeline before varying batch size.

### Reproduce the run

Use the trainer from the commit that introduced this experiment, based on
`e18d5fe`. Later revisions may change training defaults. The original RunPod
environment used Python 3.12.3 and PyTorch 2.8.0+cu129 on an NVIDIA A40.

From the repository root, activate an environment with the project dependencies
and CUDA-enabled PyTorch. Prepare `data/tinystories/train.npy` and
`data/tinystories/val.npy` with a 10,000-token vocabulary. Use a fresh output
directory for each run to avoid mixing metrics from repeated runs.

```sh
bash experiments/scripts/fp32_smoke.sh
```

The [script](scripts/fp32_smoke.sh) writes logs under `runs/a40_fp32_smoke/`
and uses `checkpoints/a40_fp32_smoke.pt` for the checkpoint. The archived
[configuration](results/nvidia_a40/raw/a40_fp32_smoke/config.json) and
[metrics](results/nvidia_a40/raw/a40_fp32_smoke/metrics.jsonl) are separate
from these outputs. The original run recorded no random seed.

### Workload and results

The model had 2,986,624 parameters across two Transformer layers with a model
width of 128, four attention heads and an FFN width of 384. Each step processed
four sequences of 64 tokens.

| Measurement | Recorded value |
| --- | ---: |
| Training steps | 30 |
| Training tokens | 7,680 |
| Total training time | 1.572 s |
| End-to-end throughput | 4,886 tokens/s |
| Peak allocated GPU memory across training windows | 88.85 MiB |
| Peak reserved GPU memory across training windows | 116 MiB |
| Validation loss at steps 15 and 30 | 8.262 → 7.439 |
| Final validation perplexity | 1,701.64 |

The trainer completed all 30 steps and both validation checks. End-to-end
throughput divides total training tokens by elapsed time including evaluation
and checkpointing. The final training window alone reached 6,298 tokens/s.

This short run establishes that the pipeline works. It is too short to estimate
steady-state throughput or judge model quality. With only 256 tokens per step,
the next question is how throughput changes as batch size increases while the
model and context length stay fixed.
