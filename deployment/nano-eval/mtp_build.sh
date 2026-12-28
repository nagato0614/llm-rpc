#!/bin/bash
set -eu
cd "$(dirname "$0")"
root="$HOME/project/llm/nano-mac-rpc"
src="$root/logs/long-context-500k-1640/fork-bound-src"
g++ -O3 -shared -fPIC -std=c++17 -I"$src/include" -I"$src/common" -I"$src/ggml/include" \
  mtp_hook.cpp -o "$root/mtp-fs-test/hook.so"
g++ -std=c++17 -O3 mtp_quality.cpp -o "$root/mtp-fs-test/compare"
