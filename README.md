# Predictive expert prefetch for Inkling-2-Mini

**6.31 → 8.20 decode tokens/s (+29.9%) on one 16 GB Tesla V100.** With native NVFP4/MXFP8 expert weights offloaded to system RAM, the 20% threshold kept all 31 Python tasks exact Inkling passed and solved one more. The test used a 128K context **allocation** with short prompts (43–88 tokens).

| Routing during decode | Same-token decode, tok/s | Gain | Python tasks passed | Mean KL from exact, nats/token (95% interval) |
|---|---:|---:|---:|---:|
| Exact, fetch on demand | 6.314 | — | 31/50 | 0 |
| Force the predicted eight | 8.153 | +29.1% | 30/50 | 0.00859 (0.00673–0.01060) |
| Skip misses up to 10% | 7.558 | +19.7% | 31/50 | **0.00467** (0.00342–0.00628) |
| Skip misses up to 20% | **8.205** | **+29.9%** | **32/50** | 0.00802 (0.00580–0.01027) |

Each mode decoded the same 2,915 reference tokens across 50 held-out MBPP problems. We also generated and graded each answer independently against 151 assertions. Free generation went from **6.311 to 8.204 tok/s**. Peak VRAM rose from **15,484 to 15,726 MiB**. The KL intervals resample whole tasks. One extra pass on 50 problems leaves substantial uncertainty about quality on new workloads. [Per-task timings and scores](results/per-task.json) · [Recompute the table](bench/README.md)

## How it works

Inkling selects 8 of 128 experts per MoE execution. A small trained head predicts their IDs **two layer executions ahead**, including across Inkling’s repeated middle layers. It uses the current token embedding, the current earlier-layer state, and the previous token’s state at the target execution. The CUDA backend starts copying the predicted experts from pinned RAM while the GPU computes intervening layers. It unpacks native weights during decode on Volta. The shipped heads averaged **6.48 of 8 correct** on a separate held-out routing test. [Predictor and training recipe](training/README.md)

In **advisory** mode the model waits for every missed expert and keeps its original routing. The **threshold** modes keep every correctly prefetched true expert, fetch a missed expert if its normalized router weight exceeds the threshold, and skip the remaining misses. Surviving contributions keep their original weights. **Forced eight** uses all eight predicted IDs and lets Inkling weight them. The 29.9% result includes prefetching **and** approximate routing.

## Run it

On Linux with CUDA, clone this repo and follow the [build and model setup](SETUP.md). It includes the trained predictor, a patch for a pinned llama.cpp revision, and a converter for the original model. Then run:

```sh
CUDA_VISIBLE_DEVICES=0 scripts/serve.sh drop20
# For exact output routing: scripts/serve.sh exact
# Reproduce all four modes on the same 50 tasks:
bash bench/run.sh
```

The server listens on localhost. The benchmark uses one sequence on one GPU with FP16 KV. For another NVIDIA GPU, set `CUDA_ARCH` at build time and choose the device using `CUDA_VISIBLE_DEVICES`. If VRAM is tight, reduce `CONTEXT` or `UBATCH` for serving. Physical layers 6–13 stay on the GPU and the other expert banks take **10.32 GiB of pinned host RAM**. Changing that split also changes which predictor heads are needed. [Porting notes](SETUP.md#other-gpus)

[Apache-2.0 license](LICENSE) · [Credits, base model and benchmark attribution](NOTICE.md)
