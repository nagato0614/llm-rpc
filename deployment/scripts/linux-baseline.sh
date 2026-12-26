#!/bin/bash
set -euo pipefail
PROJECT=/home/toru/project/llm
ROOT="$PROJECT/nano-mac-rpc"
CTX="${NANO_CTX:-500000}"
mkdir -p "$ROOT/cache/baseline-prompts-$CTX" "$ROOT/logs"
exec "$PROJECT/llama.cpp/build-cuda/bin/llama-server" \
  -m "$PROJECT/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" \
  --mmproj "$PROJECT/models/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" --no-mmproj-offload \
  --host 127.0.0.1 --port 8080 --alias nano-local \
  -c "$CTX" -np 1 -t 8 -tb 8 -b 256 -ub 128 -fa on -ctk q8_0 -ctv q8_0 \
  --load-mode auto --reasoning-effort low --predict 32768 \
  --cache-ram 1024 --cache-disk "$ROOT/cache/baseline-prompts-$CTX" --cache-disk-max-size 4096 \
  --fit off -ngl 99 --cpu-moe --no-repack --moe-cache-mib 4096 --moe-cache-cpu-share 0.5 \
  --metrics
