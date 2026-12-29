#!/bin/bash
set -euo pipefail
PROJECT=/home/toru/project/llm
ROOT="$PROJECT/nano-mac-rpc"
CTX="${NANO_CTX:-500000}"
THREADS="${NANO_THREADS:-8}"
UBATCH="${NANO_UBATCH:-128}"
LOAD_MODE="${NANO_LOAD_MODE:-auto}"
MOE_CACHE_MIB="${NANO_MOE_CACHE_MIB:-4096}"
CPU_SHARE="${NANO_MOE_CPU_SHARE:-0.5}"
PROMPT_CACHE="${NANO_PROMPT_CACHE_DIR:-$ROOT/cache/baseline-prompts-$CTX}"
mkdir -p "$PROMPT_CACHE" "$ROOT/logs"
draft=()
batch=256
if [[ ${NANO_PROFILE_KEY:-} == L2M1 ]]; then
    batch=8192
    unset LW_CHECK NANO_LW_THRESHOLD NANO_LW_TRACE LD_PRELOAD
fi
if [[ ${NANO_PROFILE_KEY:-} == FSM1 || ${NANO_PROFILE_KEY:-} == L2M1 ]]; then
    args=$(python3 "$PROJECT/nano-profiles.py" draft-args "$NANO_PROFILE_KEY")
    [[ -n $args ]] || exit 1
    mapfile -t draft <<< "$args"
fi
exec "${NANO_SERVER_BIN:-$PROJECT/llama.cpp/build-cuda/bin/llama-server}" \
  -m "$PROJECT/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" \
  --mmproj "$PROJECT/models/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" --no-mmproj-offload \
  --host 127.0.0.1 --port 8080 --alias nano-local \
  -c "$CTX" -np 1 -t "$THREADS" -tb 8 -b "$batch" -ub "$UBATCH" -fa on -ctk q8_0 -ctv q8_0 \
  --load-mode "$LOAD_MODE" --reasoning-effort low --predict "${NANO_PREDICT:-32768}" \
  --cache-ram 1024 --cache-disk "$PROMPT_CACHE" --cache-disk-max-size 4096 \
  --fit off -ngl 99 --cpu-moe --no-repack --moe-cache-mib "$MOE_CACHE_MIB" --moe-cache-cpu-share "$CPU_SHARE" \
  --metrics "${draft[@]}"
