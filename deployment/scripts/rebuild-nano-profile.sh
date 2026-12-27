#!/usr/bin/env bash
# Full source rebuild. Output is an unqualified candidate until measured again.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
input="$repo/deployment/design-study"
case ${1:-} in C|D) profile=$1 ;; *) echo "Usage: $0 C|D NEW_DIRECTORY" >&2; exit 2 ;; esac
mkdir -m700 "${2:?}"
out=$(cd "$2" && pwd)
rev=f6dff0c6952e5733465bceb0559c284e32d57036
mkdir "$out/source"
git -C "$repo" archive "$rev" | tar -xf - -C "$out/source"
cd "$out/source"
git apply --check "$input/trial2-vs-main.patch"
git apply "$input/trial2-vs-main.patch"
if [[ $profile == D ]]; then
    git apply --directory=src "$input/mask.patch"
    git apply --directory=ggml/src/ggml-cuda "$input/score.patch"
fi
sha256sum "$input"/*.patch > "$out/patches.sha256"
printf '%s\n' "$rev" "$profile" > "$out/build-id"
cmake=${NANO_CMAKE:-cmake}
"$cmake" -S . -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=ON -DGGML_AVX512=OFF \
    -DGGML_RPC=OFF -DBUILD_SHARED_LIBS=ON -DGGML_CUDA_FA=ON \
    -DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3' \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
"$cmake" --build "$out/build" --target llama-server -j "${NANO_BUILD_JOBS:-4}"
cd "$out/build/bin"
sha256sum llama-server *.so.1 libllama-server-impl.so > "$out/artifacts.sha256"
