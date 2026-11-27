Original project code and the trained expert predictor are released under the [Apache License 2.0](LICENSE). The runtime patch targets llama.cpp and includes upstream context under the [llama.cpp MIT license](licenses/llama.cpp-MIT.txt).

The base language model is [Thinking Machines Lab’s Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Its weights are downloaded from the publisher under its own Apache-2.0 license. The bundled binary contains numeric weights of the small lookahead predictor.

The evaluation uses [Mostly Basic Python Problems](https://github.com/google-research/google-research/tree/master/mbpp), Austin et al., *Program Synthesis with Large Language Models*. The runner retrieves the benchmark from its publisher. The repository includes task IDs and derived measurements. Predictor training included public [HumanEval+](https://github.com/evalplus/evalplus), [Exercism](https://github.com/exercism/problem-specifications), and public repository-repair tasks.

Related work: [jalenluorion/prefetchable-store](https://github.com/jalenluorion/prefetchable-store) describes learned expert lookahead and skipping low-weight misses for SSD-backed inference. This implementation targets system-RAM offload in llama.cpp’s CUDA backend.
