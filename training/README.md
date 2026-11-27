# The routing predictor

The 39 MiB runtime predictor has 22 heads, one for each RAM-backed target execution that has a two-execution lead. Each head standardizes three 2,304-wide vectors using its training-set feature means and inverse standard deviations. A linear projection reduces their concatenation to 128 values. A second linear layer refines the SiLU activations with a residual connection. The eight highest scores are the prefetch requests. The language model remains frozen.

Training used 80,000 original coding tokens plus 561,319 HumanEval+ completion tokens. The selected recipe balanced shorter and longer responses within each source using inverse-square-root length weights, then gave each source its original total token weight. Half the loss rewarded the true top eight and half matched a soft target derived from all 128 routing scores. Training used AdamW, batch size 1,024, up to 16 epochs and per-head validation stopping. The chosen seed was 11242026. The validation-selected predictor recovered 6.47685/8 experts on 220,000 decisions across nine held-out tasks. That routing test is separate from the 50-task MBPP inference evaluation.

## Train for your own traffic

The supplied predictor runs directly. For new training data, build the project and install **CUDA-enabled PyTorch compatible with the training GPU** in a separate environment with NumPy. Split by whole problems before collecting variants. Give each trajectory its own directory. The collector accepts one JSON object per line on stdin. Each object supplies a fully rendered Inkling chat prompt, seed, output directory, and a path whose existence requests a clean stop. For example, from the repository root:

```sh
mkdir -p work/traces/task-a
printf '%s\n' '{"rendered":"<|message_user|><|content_text|>Implement binary search in Python.<|end_message|><|message_model|><|content_text|>","seed":42,"dir":"work/traces/task-a","stop_file":"work/traces/STOP","max_new":128}' \
  | scripts/route.sh exact work/build/bin/inkling-capture work/model/dense.gguf
```

The collector saves 263,044 bytes per token plus an anchor row per trajectory. Budget about 24.5 GiB for 100,000 tokens. Row zero holds the prompt’s last token. Later rows contain the generated token, embedding, and router inputs, scores and eight selected expert IDs for all 48 executions. The previous-token feature always stays within its trajectory. Capture only prompts and completions you intend to retain.

Create a JSON manifest with `train` and `validation` lists. Each entry needs a trace directory (relative to the manifest) and a source label used for response-length weighting. For example, after collecting two different tasks:

```json
{"train":[{"dir":"traces/task-a","source":"coding"}],"validation":[{"dir":"traces/task-b","source":"coding"}]}
```

```sh
python training/train.py work/manifest.json work/new-predictor
PREDICTOR_FILE="$PWD/work/new-predictor/predictor.bin" scripts/serve.sh drop20
```

Use a new output directory for each training run. The trainer fits one head at a time. Training requires additional RAM and VRAM for the examples and optimization state; for large corpora adjust batching or use a separate training GPU. The original raw trajectories are not required to reproduce inference with the bundled weights.
