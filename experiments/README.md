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

## 2. Batch size scaling

How many more tokens can the A40 process per second as the batch grows?
The sweep kept the smoke test's 2,986,624-parameter model, FP32 precision
and 64-token context. Each run lasted 200 steps with evaluation and
checkpointing at the end. Batch 4 was measured again under this schedule.

For the scaling experiments, use the trainer at
`99e3ed6` with the environment and data described above. Run the scripts from
the repository root with fresh run directories.

```sh
bash experiments/scripts/batch_size_scaling.sh
```

Each batch size links to its configuration and metrics. Steady-state throughput
divides the tokens processed in steps 21–200 by the sum of those nine training
windows' durations. End-to-end throughput includes all 200 steps, evaluation
and checkpointing. Peak memory is the largest allocation reported across
all training windows.

| Batch | Tokens/step | Steady-state tokens/s | End-to-end tokens/s | Peak allocated (GiB) |
| ---: | ---: | ---: | ---: | ---: |
| [4](results/nvidia_a40/raw/a40_fp32_b4/) | 256 | 6,185 | 6,164 | 0.09 |
| [16](results/nvidia_a40/raw/a40_fp32_b16/) | 1,024 | 25,134 | 24,195 | 0.20 |
| [64](results/nvidia_a40/raw/a40_fp32_b64/) | 4,096 | 101,615 | 98,528 | 0.63 |
| [128](results/nvidia_a40/raw/a40_fp32_b128/) | 8,192 | 211,329 | 202,898 | 1.21 |
| [256](results/nvidia_a40/raw/a40_fp32_b256/) | 16,384 | 324,168 | 309,163 | 2.36 |
| [512](results/nvidia_a40/raw/a40_fp32_b512/) | 32,768 | 347,225 | 337,546 | 4.67 |
| [1024](results/nvidia_a40/raw/a40_fp32_b1024/) | 65,536 | 355,971 | 349,859 | 9.29 |

Increasing batch size from 256 to 1024 raised end-to-end throughput by 13.2%
while nearly quadrupling peak allocated memory. Batch 256 provided a useful
reference for testing larger models. The runs processed different numbers of
tokens, so their final losses cannot isolate the effect of batch size.

## 3. Model width and depth scaling

How does model size affect throughput when every step processes the same
16,384 tokens? Both sweeps used FP32, batch size 256, context length 64 and
200 steps. The width sweep kept two layers, 32 dimensions per head and an FFN
width of three times the model width. The depth sweep kept width 512 and
16 heads. The first row reuses the batch 256 measurement from section 2.

```sh
bash experiments/scripts/model_width_scaling.sh
bash experiments/scripts/model_depth_scaling.sh
```

| Width | Layers | Parameters | Steady-state tokens/s | End-to-end tokens/s | Peak allocated (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [128](results/nvidia_a40/raw/a40_fp32_b256/) | 2 | 2,986,624 | 324,168 | 309,163 | 2.36 |
| [256](results/nvidia_a40/raw/a40_fp32_d256/) | 2 | 6,825,216 | 223,036 | 215,039 | 2.88 |
| [512](results/nvidia_a40/raw/a40_fp32_d512/) | 2 | 17,058,304 | 122,653 | 119,196 | 3.96 |
| [512](results/nvidia_a40/raw/a40_fp32_d512_l4/) | 4 | 23,876,096 | 76,080 | 74,512 | 5.86 |
| [512](results/nvidia_a40/raw/a40_fp32_d512_l8/) | 8 | 37,511,680 | 43,007 | 42,303 | 9.65 |

The width 256 and 512 logs each contain two complete two-layer runs. The
table uses the second run in each file, matching the original lab comparison.
The first runs reached 216,395 and 119,511 end-to-end tokens/s respectively.
Each file has only one saved configuration, so the first run's settings
cannot be independently verified.

At width 512, increasing depth from two to eight layers reduced end-to-end
throughput by 64.5% and raised peak allocation from 3.96 to 9.65 GiB.
The two-layer, width 512 configuration became the reference for comparing
precision settings with the architecture and token count held fixed.

## 4. FP32 versus TF32 on the A40

How much faster can the same model train when CUDA can use TF32 for eligible
FP32 matrix multiplications? Both runs used the two-layer, width 512 model
from section 3, with 256 sequences of 64 tokens per step for 200 steps.
The comparison used a fresh FP32 baseline.

Use the trainer from the commit introducing this section and the environment
from section 1. The [script](scripts/precision_comparison.sh) preserves the
original terminal commands. Run it from the repository root with fresh output
directories under `runs/`.

```sh
bash experiments/scripts/precision_comparison.sh
```

| Measurement | [FP32](results/nvidia_a40/raw/a40_fp32_precision/) | [TF32 allowed](results/nvidia_a40/raw/a40_tf32_precision/) |
| --- | ---: | ---: |
| Matmul precision | `highest` | `high` |
| Steady-state tokens/s | 122,147 | 164,460 |
| End-to-end tokens/s | 117,631 | 157,784 |
| Steady-state step time (ms) | 134.13 | 99.62 |
| Estimated steady-state TFLOP/s | 8.84 | 11.91 |
| Reference peak TFLOP/s | 37.4 | 74.8 |
| Model FLOPs utilization (MFU) | 23.65% | 15.92% |
| Peak allocated memory (GiB) | 3.957 | 3.957 |
| Final validation loss | 2.964 | 2.995 |

Using the measurement windows defined in section 2, allowing TF32 raised
throughput by 34.6% and reduced step time by 25.7%. MFU fell because the
reference peak doubled while estimated model TFLOP/s rose by about a third.
The trainer reported TF32 disabled for the first run and enabled for the
second. These settings alone cannot establish which kernels used TF32.

Both runs retained FP32 tensor storage and recorded the same peak allocation.
That raised the next question. Could BF16 mixed precision reduce memory use
as well as step time? With one run per setting and no recorded seed, the
validation losses are descriptive only.

## 5. BF16 mixed precision

Would lower precision for eligible forward operations also reduce peak
memory? This run kept the model and 16,384 tokens per step from section 4.
The trainer enabled BF16 autocast for the model forward pass during training
and validation. It converted logits to FP32 for cross-entropy and kept model
parameters and AdamW state in FP32. Remaining FP32 matrix multiplications
used the `highest` setting.

Use the trainer from the commit introducing this section and the setup in
section 1. Run the [BF16 script](scripts/bf16_scaling.sh) from the repository
root with a fresh `runs/a40_bf16_precision/` directory.

```sh
bash experiments/scripts/bf16_scaling.sh
```

| Measurement | FP32 | TF32 allowed | [BF16](results/nvidia_a40/raw/a40_bf16_precision/) |
| --- | ---: | ---: | ---: |
| Steady-state tokens/s | 122,147 | 164,460 | 189,682 |
| End-to-end tokens/s | 117,631 | 157,784 | 180,561 |
| Steady-state step time (ms) | 134.13 | 99.62 | 86.38 |
| Reference peak TFLOP/s | 37.4 | 74.8 | 149.7 |
| Estimated MFU | 23.65% | 15.92% | 9.17% |
| Peak allocated memory (GiB) | 3.957 | 3.957 | 3.646 |
| Final validation loss | 2.964 | 2.995 | 2.916 |

BF16 delivered 55.3% more steady-state tokens/s than FP32 and 15.3% more
than TF32. Peak allocated memory fell by 7.9% relative to FP32. The FP32
logits alone occupy 625 MiB at this batch size and vocabulary size. The
window peaks cannot identify which tensors were live at the peak.

Each setting had one unseeded run, so the loss differences give little
evidence about model quality. The BF16 run at context length 64 became the
reference for testing longer sequences at a fixed number of tokens per step.

## 6. Context length at a fixed token budget

What changes when the same 16,384 tokens are arranged into longer sequences?
The [context sweep](scripts/context_length_scaling.sh) used the BF16 trainer
at `379ace9` and the two-layer model from section 5. Each run lasted 200 steps.
The first row reuses the BF16 precision run.

```sh
bash experiments/scripts/context_length_scaling.sh
```

| Context | Batch | Steady-state tokens/s | End-to-end tokens/s | Peak allocated (GiB) |
| ---: | ---: | ---: | ---: | ---: |
| [64](results/nvidia_a40/raw/a40_bf16_precision/) | 256 | 189,682 | 180,561 | 3.65 |
| [128](results/nvidia_a40/raw/a40_bf16_t128/) | 128 | 172,347 | 165,090 | 3.83 |
| [256](results/nvidia_a40/raw/a40_bf16_t256/) | 64 | 143,243 | 137,901 | 4.21 |
| [512](results/nvidia_a40/raw/a40_bf16_t512/) | 32 | 105,846 | 102,641 | 4.96 |
| [1024](results/nvidia_a40/raw/a40_bf16_t1024/) | 16 | 69,903 | 68,570 | 8.45 |

From context 64 to 1024, estimated FLOPs per token grew 16.3% while steady-state
step time rose from 86.38 to 234.38 ms (2.71×). At fixed batch × context,
the number of attention scores grows linearly with context. One BF16 score
tensor per layer would grow from 32 to 512 MiB. The FLOPs estimate leaves
out the cost of moving those values. Profiling can help identify which
operations became more expensive.

## 7. Profiling a training step

Use `--profile` for a separate diagnostic run. The trainer executes ten
warmup updates, waits for outstanding CUDA work, captures three updates
and exits before normal validation and checkpointing. This mode uses its
own step count even when the command specifies more iterations.

The [profiler](../cs336_basics/instrumentation/training_profiler.py) records
CPU activity and, on CUDA, device activity. Named regions cover learning rate
scheduling, gradient clearing, data loading, forward, loss, backward, clipping
and the optimizer update. Under the run directory, `profile/operator_summary.txt`
shows the top 30 aggregated rows by self time. Open `profile/training_trace.json`
in Perfetto to inspect individual events, including regions outside the top 30.
Use unprofiled runs for throughput comparisons.

## 8. Where did the extra time go?

Run [the two profiles](scripts/bf16_context_profiling.sh) with the trainer
at `4ecbbfa` to retain the original gradient clipping and blocking transfers.

```sh
bash experiments/scripts/bf16_context_profiling.sh
```

| Three captured steps | [Context 64](results/nvidia_a40/raw/profile_bf16_t64/profile/operator_summary.txt) | [Context 1024](results/nvidia_a40/raw/profile_bf16_t1024/profile/operator_summary.txt) |
| --- | ---: | ---: |
| Aggregate self CUDA time | 252.371 ms | 700.148 ms |
| Division calls | 195 | 195 |
| Division self CUDA time | 16.323 ms | 122.910 ms |
| First CPU stream wait inside clipping | 32.949 ms | 198.755 ms |

Division took 7.5× as much device time at the same call count. The table
groups operations across the model, so it cannot attribute all of that
increase to attention.

In the local traces, the CPU evaluated a CUDA scalar inside
`gradient_clipping`. In Perfetto, follow `aten::is_nonzero` through
`aten::item` to `cudaStreamSynchronize` and compare the GPU stream over that
interval. The GPU was still executing queued work. How much of the CPU wait
could actually be recovered in training throughput?

The archive retains configurations and operator summaries. Full training
traces stay local because of their size. Regenerate them with the profiling
scripts to inspect event ordering. Individual timings vary across runs.

## 9. Does removing the clipping wait speed up training?

The baseline branches on the gradient norm. The branchless variant computes
the scale on the device and always applies it. Near the threshold, the
epsilon can cause a small numerical difference. Foreach groups the scaling
operations while keeping the same norm computation. The new trainer defaults
to branchless clipping and seeds PyTorch and NumPy with 42.

Use the trainer from this section's commit. Both scripts select each variant
explicitly at contexts 64 and 1024 with 16,384 tokens per step.

```sh
bash experiments/scripts/gradient_clipping_comparison.sh
bash experiments/scripts/gradient_clipping_profiling.sh
```

| Clipping | T64 steady-state | T64 end-to-end | T1024 steady-state | T1024 end-to-end |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 193,198 | 182,563 | 70,004 | 68,576 |
| Branchless | 193,498 | 185,015 | 69,953 | 68,527 |
| Foreach | 193,494 | 184,801 | 69,946 | 68,570 |

All rates are tokens/s. The [archive](results/nvidia_a40/raw/) uses
`a40_bf16_clip_*` for benchmarks and `profile_bf16_clip_*` for profiles.
Validation losses matched across variants at each context length.

At T1024, the first baseline step showed a 201.52 ms CPU wait in clipping.
With branchless clipping, the next batch's blocking transfer exposed the
wait in data loading. Steady-state throughput differed by less than 0.2%
across variants at either length. One run per configuration gives no clear
evidence of a sustained speedup.

## 10. Following the wait into data loading

With branchless clipping and seed 42 fixed, the [transfer comparison](scripts/data_loading_experiment.sh)
tested blocking copies, non-blocking copies from pageable memory and
non-blocking copies after pinning each batch. The trainer defaults to blocking
copies. Each step transfers 256 KiB of input and target token IDs.

```sh
bash experiments/scripts/data_loading_experiment.sh benchmark 64
bash experiments/scripts/data_loading_experiment.sh benchmark 1024
bash experiments/scripts/data_loading_experiment.sh profile 64
bash experiments/scripts/data_loading_experiment.sh profile 1024
```

| Transfer | T64 steady-state | T64 end-to-end | T1024 steady-state | T1024 end-to-end |
| --- | ---: | ---: | ---: | ---: |
| Blocking | 193,655 | 183,992 | 69,994 | 68,651 |
| Non-blocking | 193,879 | 185,207 | 70,042 | 68,720 |
| Pinned | 193,898 | 185,344 | 70,034 | 68,711 |

All rates are tokens/s. The [archive](results/nvidia_a40/raw/) uses
`a40_bf16_data_*` for benchmarks and `profile_bf16_data_*` for profiles.
The [GPU telemetry](results/nvidia_a40/raw/data_loading_gpu_metrics.csv)
samples activity once per second, too slowly to resolve individual steps.

At T1024, the blocking trace showed two waits above 180 ms during data loading.
With non-blocking transfers, the only long named synchronization was a
234.679 ms device wait outside the training steps at the end of capture.
This is consistent with the profiler waiting for queued GPU work to finish.

The largest steady-state throughput gain was 0.13% across these single runs.
The CPU could submit work earlier, but training still waited for the GPU to
finish roughly the same workload. The traces show why a long CPU wait alone
is a poor estimate of the time an optimization can save.
