#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
src="$root/work/llama.cpp"
build="$root/work/build"
rev=690b87d88151dbd775bb6eff5581663688785928
if [[ ! -d "$src/.git" ]]; then
    mkdir -p "$src"
    git -C "$src" init -q
    git -C "$src" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]]
patch="$root/patches/inkling-native-prefetch.patch"
if git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
    echo 'Native routing patch is already applied'
else
    git -C "$src" apply --check "$patch"
    git -C "$src" apply "$patch"
fi
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-70}" -DGGML_CUDA=ON \
    -DGGML_NATIVE=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_MTMD=OFF
cmake --build "$build" --target llama-server -j "${JOBS:-4}"
cuda_root=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
"${CXX:-c++}" -O2 -std=c++17 -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" \
    -I"$cuda_root/include" "$root/bench/eval.cpp" -L"$build/bin" -Wl,-rpath-link,"$build/bin" \
    -L"$cuda_root/lib64" -lllama -lggml -lggml-base -lcudart -o "$build/bin/inkling-eval"
"${CXX:-c++}" -O2 -std=c++17 -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" \
    "$root/training/capture.cpp" -L"$build/bin" -Wl,-rpath-link,"$build/bin" \
    -lllama -lggml -lggml-base -o "$build/bin/inkling-capture"
