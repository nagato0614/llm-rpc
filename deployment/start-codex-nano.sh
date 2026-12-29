#!/usr/bin/env bash
# Run Codex in the current Mac project with inference on the Linux Nano server.
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
fans=off
memory=off
profile=stable
predict=128000
kv_reuse=off
while [[ ${1:-} == --kv-reuse || ${1:-} == --fans || ${1:-} == --profile || ${1:-} == --memory ]]; do
    case "$1:${2:-}" in
        --kv-reuse:on|--kv-reuse:off) kv_reuse=$2 ;;
        --memory:on|--memory:off) memory=$2 ;;
        --fans:on|--fans:off) fans=$2 ;;
        --profile:stable|--profile:fastest|--profile:legacy|--profile:mtp1|--profile:mtp2) profile=$2 ;;
        *) echo "Invalid option: $1 ${2:-}" >&2; exit 2 ;;
    esac
    shift 2
done
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: $0 [--profile stable|fastest|legacy|mtp1|mtp2] [--fans on|off] [--memory on|off] [--kv-reuse on|off] [--status | --list-profiles | --stop] [--check | --list-models | Codex arguments...]"
    echo "新規サーバーの1応答あたりの既定生成上限: $predict tokens"
    echo "--fans on: Linuxの制御可能なファンをセッション中100%に設定（既定off）"
    echo "--memory on|off: メモリーの読み込みと生成をまとめて切り替え（既定off）"
    echo "--kv-reuse on: 実験版の圧縮時KV再利用（500K上限・450K圧縮、品質基準未達、既定off）"
    echo "Example: $0 -C ~/project/my-app"
    exit 0
fi
# A private evaluation lease owns its server, prompt cache and lifetime.
lease_cmd="NANO_PREDICT=$predict bash ~/project/llm/start-nano-fast.sh --profile $profile --lease"
remote_port=8080
if [[ -n ${NANO_READ_RUN:-} ]]; then
    [[ $NANO_READ_RUN =~ ^long-[a-z0-9-]+$ && $profile =~ ^(stable|mtp1|mtp2)$ && $kv_reuse == off ]] || exit 2
    [[ ${1:-} == exec ]] || exit 2
    remote_port=19371
    lease_cmd="cd ~/project/llm/nano-mac-rpc/$NANO_READ_RUN/deployment/nano-eval && exec python3 -u read_lease.py $profile"
elif [[ $profile == mtp* ]]; then
    echo "MTP profiles require a private NANO_READ_RUN" >&2
    exit 2
fi
host=toru@192.168.1.13
ssh_opts=(-i "$HOME/.ssh/id_ed25519_nano_linux" -o IdentitiesOnly=yes -o BatchMode=yes
    -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ConnectTimeout=10
    -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
case "${1:-}" in
    --stop)
        if (( $# != 1 )); then echo "--stop は単独で指定してください。" >&2; exit 2; fi
        exec ssh "${ssh_opts[@]}" "$host" "bash ~/project/llm/start-nano-fast.sh --stop"
        ;;
    --status|--list-profiles) exec ssh "${ssh_opts[@]}" "$host" "bash ~/project/llm/start-nano-fast.sh $1" ;;
esac
# One private forward per Codex session; parallel sessions can close independently.
dir=$(mktemp -d /tmp/nano-codex.XXXXXXXX)
socket="$dir/ssh"
fan_pid=
lease_pid=
gateway_pid=
cleanup() {
    if [[ -n $gateway_pid ]]; then
        kill "$gateway_pid" 2>/dev/null || true
        wait "$gateway_pid" 2>/dev/null || true
        rm -f "$dir/gateway.out"
    fi
    if [[ -n $fan_pid ]]; then
        exec 3>&-
        if ! wait "$fan_pid"; then
            echo "Linuxのファン制御がエラーで終了しました。上の診断を確認してください。" >&2
        fi
        rm -f "$dir/fans.in" "$dir/fans.out"
    fi
    ssh "${ssh_opts[@]}" -S "$socket" -O exit "$host" >/dev/null 2>&1 || true
    if [[ -n $lease_pid ]]; then
        exec 4>&-
        wait "$lease_pid" || true
        rm -f "$dir/lease.in" "$dir/lease.out"
    fi
    rmdir "$dir" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 143' TERM
if [[ $fans == on ]]; then
    mkfifo "$dir/fans.in" "$dir/fans.out"
    exec 3<>"$dir/fans.in"
    ssh "${ssh_opts[@]}" -T "$host" \
        'test -x /usr/local/sbin/nano-full-fans || { echo "Linuxのファン制御を初期設定してください（deployment/README.md）。" >&2; exit 1; }; exec sudo -n -- /usr/local/sbin/nano-full-fans' \
        <"$dir/fans.in" >"$dir/fans.out" 3>&- &
    fan_pid=$!
    if ! IFS= read -r ready <"$dir/fans.out" || [[ $ready != READY ]]; then
        echo "ファンを100%に設定できなかったため、起動を中止しました。" >&2
        exit 1
    fi
fi
mkfifo "$dir/lease.in" "$dir/lease.out"
exec 4<>"$dir/lease.in"
ssh "${ssh_opts[@]}" -T "$host" "$lease_cmd" \
    <"$dir/lease.in" >"$dir/lease.out" 3>&- 4>&- &
lease_pid=$!
ready=no
while IFS= read -r line; do
    if [[ $line == NANO_READY ]]; then ready=yes; break; fi
    echo "$line" >&2
done <"$dir/lease.out"
[[ $ready == yes ]] || exit 1
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
ssh "${ssh_opts[@]}" -M -S "$socket" -fNT -o ExitOnForwardFailure=yes \
    -L "127.0.0.1:$port:127.0.0.1:$remote_port" "$host" 3>&-
if [[ $kv_reuse == on ]]; then
    gateway="$here/nano-rpc/kv-reuse/gateway.py"
    if [[ ! -f $gateway ]]; then gateway="$here/kv-reuse/gateway.py"; fi
    echo "実験版KV再利用を有効化（500K上限・450K圧縮、数値品質基準未達）" >&2
    mkfifo "$dir/gateway.out"
    python3 "$gateway" "$port" "$$" >"$dir/gateway.out" 3>&- 4>&- &
    gateway_pid=$!
    if ! IFS= read -r port <"$dir/gateway.out" || [[ ! $port =~ ^[0-9]+$ ]]; then
        echo "KV再利用の中継を起動できませんでした。" >&2
        exit 1
    fi
fi
args=(--base-url "http://127.0.0.1:$port/v1")
if [[ $kv_reuse == on ]]; then args+=(--kv-reuse); fi
case "${1:-}" in
    --check|--list-models) args+=("$1"); shift ;;
esac
unset LOCAL_LLM_API_KEY
memory_enabled=false
if [[ $memory == on ]]; then memory_enabled=true; fi
python3 "$here/codex-local.py" "${args[@]}" -- \
    -c "features.memories=$memory_enabled" \
    -c "memories.use_memories=$memory_enabled" \
    -c "memories.generate_memories=$memory_enabled" "$@" 3>&- 4>&-
