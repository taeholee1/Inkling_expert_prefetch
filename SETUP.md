# Build and prepare the model

The reference machine used Linux x86-64, a PCIe V100 16 GB at 150 W, CUDA 12.9, and 64 GB of system RAM. Set aside at least 30 GB of free disk for the checkpoint, dense GGUF, build tree and benchmark scratch, plus space for Python dependencies. The full setup uses text inference only.

## Build

Install Git, CMake, Ninja, a C++17 compiler, OpenSSL development headers, Python 3.12 and its venv module, a compatible NVIDIA driver, and the CUDA toolkit (including cuBLAS and the NVML development header). The V100 build requires a toolkit with offline SM70 support. Point `CUDA_HOME` and `PATH` at the toolkit. If `nvml.h` was installed separately, add its include directory to `CPATH`.

```sh
git clone https://github.com/taeholee1/Inkling_expert_prefetch.git
cd Inkling_expert_prefetch
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
CUDA_ARCH=70 JOBS=4 bash scripts/build.sh
```

The script checks out [llama.cpp at 690b87d](https://github.com/ggml-org/llama.cpp/tree/690b87d88151dbd775bb6eff5581663688785928), applies the included patch, and builds the server, benchmark, and trace collector under `work/build/bin`.

## Prepare the model

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r scripts/converter-requirements.txt
python scripts/prepare.py
sha256sum -c predictor/SHA256SUMS
```

The preparation script downloads the pinned [Inkling-2-Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6) with a main-shard allowlist and verifies its SHA-256. To reuse an existing download, run `python scripts/prepare.py --checkpoint /path/to/checkpoint`. Keep the safetensors file in place. The layout file records its absolute location. Regenerate the layout after moving the shard. The measured dense GGUF SHA-256 was `136de38faf4ac5d8fccf7fb7c950e825d90a91a8865c687e9857b1359727805d` with the checkpoint stored in a directory named for the revision. The converter may include the input directory name in metadata. The small GGUF expert entries stand in for banks in that shard, so use the patched runtime and the GGUF together.

## Serve

```sh
CUDA_VISIBLE_DEVICES=0 PORT=8080 scripts/serve.sh drop20
# In a second terminal:
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling","messages":[{"role":"user","content":"Write a Python function to find the median."}],"temperature":0,"max_tokens":256}'
```

Modes are `exact`, `advisory`, `forced8`, `drop10` and `drop20`. Each fresh process loads the selected mode. The two threshold modes and forced-eight can change generated text. The CUDA backend writes prefetch and routing counters when the process exits normally. The reported 50-task benchmark is available separately through [bench/run.sh](bench/README.md).

## Other GPUs

- Select the GPU at launch. A single visible card becomes logical CUDA0. Set `CUDA_ARCH` to the compute capability supported by your CUDA toolkit and card (for example, 80 for A100). The reported throughput is from SM70.
- For serving, `CONTEXT=32768 UBATCH=64 scripts/serve.sh drop20` reduces KV and compute memory. The benchmark keeps the measured 131,072-position context and 128-token microbatch in `bench/eval.cpp`. Record changes alongside timings. Pinned host allocations must fit available system RAM.
- Expert placement is compiled in. To move physical layers, keep the residency test in `inkling-native.cuh`, the target-step test in `prefetch.cuh`, the policy eligibility check in `llama-graph.cpp`, and the exported head list in `training/train.py` consistent. Layers 6–17 run three times, so each eligible **execution** needs its own head. Re-export or retrain for the new placement.
