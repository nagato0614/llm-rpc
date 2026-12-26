#!/bin/bash
set -euo pipefail
ROOT=/home/toru/project/llm/nano-mac-rpc
CMAKE=/home/toru/project/llm/.tools/cmake-3.31.8-linux-x86_64/bin/cmake
export PATH="/usr/local/cuda/bin:$PATH"
"$CMAKE" -S "$ROOT/src" -B "$ROOT/build-cuda-rpc" \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_RPC=ON -DGGML_METAL=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
"$CMAKE" --build "$ROOT/build-cuda-rpc" --target ggml-rpc-server llama-server -j 6
"$ROOT/build-cuda-rpc/bin/llama-server" --list-devices
