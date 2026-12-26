#!/usr/bin/env bash
# Run Codex in the current Mac project with inference on the Linux Nano server.
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: $0 [--check | --list-models | Codex arguments...]"
    echo "Example: $0 -C ~/project/my-app"
    exit 0
fi
host=toru@192.168.1.13
ssh_opts=(-i "$HOME/.ssh/id_ed25519_nano_linux" -o IdentitiesOnly=yes -o BatchMode=yes
    -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ConnectTimeout=10
    -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
ssh "${ssh_opts[@]}" "$host" 'bash ~/project/llm/start-nano-fast.sh'
# One private forward per Codex session; parallel sessions can close independently.
dir=$(mktemp -d /tmp/nano-codex.XXXXXXXX)
socket="$dir/ssh"
cleanup() {
    ssh "${ssh_opts[@]}" -S "$socket" -O exit "$host" >/dev/null 2>&1 || true
    rmdir "$dir" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 143' TERM
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
ssh "${ssh_opts[@]}" -M -S "$socket" -fNT -o ExitOnForwardFailure=yes \
    -L "127.0.0.1:$port:127.0.0.1:8080" "$host"
args=(--base-url "http://127.0.0.1:$port/v1")
case "${1:-}" in
    --check|--list-models) args+=("$1"); shift ;;
esac
unset LOCAL_LLM_API_KEY
python3 "$here/codex-local.py" "${args[@]}" -- "$@"
