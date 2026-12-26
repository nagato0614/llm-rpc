#!/bin/bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
export CC=/usr/bin/clang
export CXX=/usr/bin/clang++
cmake -S "$ROOT/src-cache" -B "$ROOT/build-metal-rpc-cache" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_RPC=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build "$ROOT/build-metal-rpc-cache" --target llama-server ggml-rpc-server test-backend-ops -j 6
clang++ -std=c++17 -O2 -I "$ROOT/src-cache/ggml/include" \
  "$ROOT/tests/rpc-cache-transfer.cpp" -L "$ROOT/build-metal-rpc-cache/bin" \
  -lggml -lggml-base -lggml-rpc -Wl,-rpath,"$ROOT/build-metal-rpc-cache/bin" \
  -o "$ROOT/build-metal-rpc-cache/bin/test-rpc-cache-transfer"
