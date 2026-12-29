#!/bin/bash
set -eu
cd ~/project/llm
cmake=$PWD/.tools/cmake-3.31.8-linux-x86_64/bin/cmake
mkdir -p nano-short-v1
cd nano-short-v1
sha=cf11ccf42ac683a251039bb1353d98f52855d5b3
url=https://github.com/ggml-org/llama.cpp.git
if [ ! -d official ]; then
 git clone --filter=blob:none --no-checkout "$url" official
 git -C official checkout --detach "$sha"
fi
test "$(git -C official remote get-url origin)" = "$url"
git -C official merge-base --is-ancestor "$sha" origin/HEAD
test "$(git -C official rev-parse HEAD)" = "$sha"
test -z "$(git -C official status --porcelain)"
"$cmake" -S official -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_WEBUI=OFF
"$cmake" --build build --target llama-server -j8
