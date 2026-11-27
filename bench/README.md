# Reproduce the benchmark

With Python 3.12 and NumPy installed, `python bench/metrics.py` recomputes the published results from the numeric [per-task measurements](../results/per-task.json). Every row contains a public MBPP task ID, token counts, elapsed decode times, pass flags, and the sums used for mean KL and reference negative log likelihood.

For a fresh run, complete [setup](../SETUP.md), install the Linux runtime library `libseccomp.so.2` (Ubuntu package `libseccomp2`), and run:

```sh
CUDA_VISIBLE_DEVICES=0 bash bench/run.sh
```

Use an idle GPU. The runner reconstructs the frozen suite from [Google Research’s sanitized MBPP](https://github.com/google-research/google-research/tree/master/mbpp), checks both the upstream file hash and the reconstructed suite hash, and checks each reference solution and empty submission. The 50 IDs were the first half of a seeded draw from 231 eligible test problems after screening against predictor training and prior evaluations. We kept the two original blocks of 25 and their mode order.

Each mode starts with a fresh context per prompt. A teacher-forced pass times the same reference sequence on every mode, including logits readback and greedy selection. It excludes prompt processing and loss arithmetic. A separate free-running pass generates up to 512 tokens and stops at a closing code fence or end marker. Pass@1 requires every published assertion for that task. The grader runs generated Python in a time- and memory-limited, syscall-filtered child process. Run benchmarking in an isolated environment.

We compute forward KL over the entire vocabulary at each reference position, using exact Inkling as the reference distribution. The pooled mean gives each token equal weight. The 95% percentile interval resamples 50 whole tasks with replacement 30,000 times (seed 20261127). It measures variation across tasks. It does not quantify machine-to-machine variation. The runner records the selected device’s memory every 500 ms with nvidia-smi in each block’s `*-vram.csv`. The published peaks use the same sampling interval.

The default output is `work/benchmark/`. Supply a fresh output directory as the first argument to preserve a previous run. Each block temporarily stores exact FP32 logits locally. Generated answers, scores, and `per-task.json` remain in the output directory. Original public inputs and benchmark attribution belong to [Google Research MBPP](https://github.com/google-research/google-research/blob/master/mbpp/README.md).

**Release check.** A fresh build from the pinned upstream commit reproduced the recorded generated token IDs, grades, and per-position KL for MBPP/74 in all four modes. The published 50-task numbers come from the full benchmark run. The per-task records regenerate its headline metrics without a GPU.
