#!/bin/bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
REV=cf11ccf42ac683a251039bb1353d98f52855d5b3
REMOTE=/home/toru/project/llm/nano-mac-rpc
SSH=(ssh -i "$HOME/.ssh/id_ed25519_nano_linux" -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ServerAliveInterval=15 -o ServerAliveCountMax=3 toru@192.168.1.13)
mkdir -p "$ROOT/logs" "$ROOT/state" "$ROOT/models" "$ROOT/src" "$ROOT/codex-home"
chmod 700 "$ROOT/state" "$ROOT/codex-home"
"${SSH[@]}" "mkdir -p '$REMOTE/src' '$REMOTE/logs' '$REMOTE/state'; git -C /home/toru/project/llm/llama.cpp archive --format=tar '$REV' > '$REMOTE/state/source.tar'; sha256sum '$REMOTE/state/source.tar'; tar -xf '$REMOTE/state/source.tar' -C '$REMOTE/src'"
"${SSH[@]}" "cat '$REMOTE/state/source.tar'" > "$ROOT/state/source.tar.part"
mv "$ROOT/state/source.tar.part" "$ROOT/state/source.tar"
shasum -a 256 "$ROOT/state/source.tar"
tar -xf "$ROOT/state/source.tar" -C "$ROOT/src"
printf '%s\n' "$REV" > "$ROOT/state/revision.txt"
"${SSH[@]}" "printf '%s\\n' '$REV' > '$REMOTE/state/revision.txt'"
"${SSH[@]}" "systemctl --user show mistral-nano.service mistral-nano-api.service --property=Id,ActiveState,SubState,ExecStart; sha256sum /home/toru/project/llm/start-mistral-nano.sh /home/toru/project/llm/mistral-nano-api-proxy.mjs; nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv; free -h" > "$ROOT/state/linux-before.txt"
printf 'Source prepared: %s\n' "$REV"
