#!/bin/bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
export CC=/usr/bin/clang
export CXX=/usr/bin/clang++
cmake -S "$ROOT/src" -B "$ROOT/build-metal-rpc" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_RPC=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$ROOT/build-metal-rpc" --target llama-server ggml-rpc-server -j 6
"$ROOT/build-metal-rpc/bin/llama-server" --list-devices
