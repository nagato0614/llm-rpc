#!/usr/bin/env bash
# Start the Linux CUDA server and wait until the Nano Responses API is ready.
set -euo pipefail
root="$HOME/project/llm/nano-mac-rpc"
unit=nano-fast.service
runtime="$root/fast-runtime/bin"
url=http://127.0.0.1:8080
if (( $# > 1 )); then echo "Usage: $0 [--stop]" >&2; exit 2; fi
case "${1:-}" in
    --stop) systemctl --user stop "$unit"; exit ;;
    --help|-h) echo "Usage: $0 [--stop]"; exit ;;
    "") ;;
    *) echo "Usage: $0 [--stop]" >&2; exit 2 ;;
esac
if [[ ! -x "$runtime/llama-server" || ! -r "$root/linux-baseline.sh" ]]; then
    echo "Nano runtime missing: $runtime/llama-server or $root/linux-baseline.sh" >&2
    exit 1
fi
exec 9>"${XDG_RUNTIME_DIR:?}/nano-fast-start.lock"
flock -x 9
if ! systemctl --user is-active --quiet "$unit"; then
    busy=$(systemctl --user list-units --no-legend --plain --state=active,activating \
        'nano-long-bench-*.service' 'nano-long-formal-*.service' 'nano-mac-rpc-rpc.service')
    if [[ -n "$busy" ]] || [[ -n "$(ss -H -ltn 'sport = :8080')" ]]; then
        echo "Linux の GPU または 8080 番は別のサーバー・測定が使用中です。" >&2
        printf '%s\n' "$busy" >&2
        ss -H -ltnp 'sport = :8080' >&2
        exit 1
    fi
    systemd-run --user --collect --unit="$unit" --service-type=exec \
        --setenv="LD_LIBRARY_PATH=$runtime" --setenv="NANO_SERVER_BIN=$runtime/llama-server" \
        --setenv=NANO_CTX=534528 --setenv=NANO_THREADS=8 --setenv=NANO_UBATCH=32 \
        --setenv=NANO_LOAD_MODE=dio --setenv=NANO_MOE_CACHE_MIB=5120 --setenv=NANO_MOE_CPU_SHARE=0.5 \
        --setenv="NANO_PROMPT_CACHE_DIR=$root/cache/fast-prompts-534528" \
        /bin/bash "$root/linux-baseline.sh"
fi
for ((i=0; i<300; i++)); do
    if ! systemctl --user is-active --quiet "$unit"; then
        journalctl --user -u "$unit" -n 15 --no-pager >&2
        exit 1
    fi
    if curl --noproxy '*' --fail --silent --max-time 2 "$url/health" >/dev/null; then
        curl --noproxy '*' --fail --silent --show-error --max-time 5 "$url/v1/models" |
            python3 -c 'import json,sys; sys.exit({m["id"] for m in json.load(sys.stdin)["data"]} != {"nano-local"})'
        echo "nano-local ready: $url/v1"
        exit 0
    fi
    sleep 2
done
echo "Nano のロード待ちがタイムアウトしました。journalctl --user -u $unit を確認してください。" >&2
exit 1
