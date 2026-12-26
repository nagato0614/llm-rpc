#!/bin/bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
REMOTE=/home/toru/project/llm
SSH=(ssh -i "$HOME/.ssh/id_ed25519_nano_linux" -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ServerAliveInterval=15 -o ServerAliveCountMax=3 toru@192.168.1.13)
MODELS=(NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf)
"${SSH[@]}" "cd '$REMOTE/models'; sha256sum '${MODELS[0]}' '${MODELS[1]}'" > "$ROOT/state/models-linux.sha256"
for name in "${MODELS[@]}"; do
  /usr/bin/rsync -av --partial --progress \
    -e "ssh -i $HOME/.ssh/id_ed25519_nano_linux -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ServerAliveInterval=15 -o ServerAliveCountMax=3" \
    "toru@192.168.1.13:$REMOTE/models/$name" "$ROOT/models/"
done
cd "$ROOT/models"
shasum -a 256 "${MODELS[@]}" > "$ROOT/state/models-mac.sha256"
diff -u "$ROOT/state/models-linux.sha256" "$ROOT/state/models-mac.sha256"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$ROOT/state/models-verified.txt"
printf 'Both model SHA-256 values match.\n'
