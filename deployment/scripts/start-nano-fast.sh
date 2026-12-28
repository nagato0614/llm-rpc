#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root="$here/nano-mac-rpc"
unit=nano-fast.service
url=http://127.0.0.1:8080
profile=stable
lease=no
meta() { python3 "$here/nano-profiles.py" "$@"; }
state() { systemctl --user show "$unit" -p MainPID --value; }
status() {
    systemctl --user show "$unit" -p ActiveState -p SubState -p MainPID
    if systemctl --user is-active --quiet "$unit"; then
        local pid key
        pid=$(state)
        key=$(tr '\0' '\n' < "/proc/$pid/environ" | sed -n 's/^NANO_PROFILE_KEY=//p')
        key=${key:-A}
        echo "profile=$key"
        meta describe "$key"
        meta verify "$key" "$pid"
    fi
}
case ${1:-} in
    --list-profiles) meta list; exit ;;
    --status) status; exit ;;
    --profile) profile=${2:?}; shift 2 ;;
    --help|-h) echo "Usage: $0 [--profile stable|fastest|legacy] [--status|--list-profiles|--stop]"; exit ;;
    --stop|"") ;;
    *) exit 2 ;;
esac
case "$profile" in stable|fastest|legacy) ;; *) exit 2 ;; esac
if [[ ${1:-} == --lease ]]; then lease=yes; shift; fi
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --stop ) ]]; then exit 2; fi
key=$(meta resolve "$profile")
read -r cache ub runtime ctx threads load share < <(meta settings "$key")
exec 9>"${XDG_RUNTIME_DIR:?}/nano-fast-start.lock"
flock -x 9
exec 8>"$XDG_RUNTIME_DIR/nano-fast-session.lock"
if systemctl --user is-active --quiet "$unit"; then
    pid=$(state)
    current=$(tr '\0' '\n' < "/proc/$pid/environ" | sed -n 's/^NANO_PROFILE_KEY=//p')
    current=${current:-A}
    if [[ $current != "$key" || ${1:-} == --stop ]]; then
        if ! flock -xn 8 || [[ -n $(ss -Htn state established 'sport = :8080') ]]; then
            echo "使用中のNano $current。セッションと推論の終了後に再実行してください。" >&2
            exit 1
        fi
        meta verify "$current" "$pid"
        curl --noproxy '*' -fsS --max-time 5 "$url/slots" |
            python3 -c 'import json,sys; rows=json.load(sys.stdin); sys.exit(not rows or any(s["is_processing"] for s in rows))'
        if [[ ${1:-} != --stop ]]; then meta verify "$key"; fi
        systemctl --user stop "$unit"
    fi
fi
if [[ ${1:-} == --stop ]]; then exit; fi
if ! systemctl --user is-active --quiet "$unit"; then
    busy=$(systemctl --user list-units --no-legend --plain --state=active,activating \
        'nano-long-bench-*.service' 'nano-long-formal-*.service' 'nano-mac-rpc-rpc.service' 'nano-baseline-*.service')
    if [[ -n "$busy" || -n $(ss -H -ltn 'sport = :8080') || -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
        echo "GPU、8080または測定ジョブが使用中です。終了後に再実行してください。" >&2
        echo "$busy" >&2
        exit 1
    fi
    meta verify "$key"
    nvidia-smi --query-gpu=memory.free,memory.used --format=csv
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free_mib < 9100 + cache )) || ! awk '/MemAvailable:/ {exit !($2 > 51000000)}' /proc/meminfo; then
        echo "VRAMまたはRAM不足。空き容量を確認してください。" >&2
        exit 1
    fi
    free -h
    features=()
    mapfile -t features < <(meta features "$key")
    prompt="$root/cache/fast-prompts-$ctx"
    if [[ $key != A ]]; then prompt="$prompt-$key"; fi
    predict=${NANO_PREDICT:-128000}
    [[ $predict =~ ^[1-9][0-9]*$ ]] || exit 2
    systemd-run --user --collect --unit="$unit" --service-type=exec \
        --setenv="NANO_PROFILE_KEY=$key" --setenv="NANO_PREDICT=$predict" "${features[@]}" \
        --setenv="LD_LIBRARY_PATH=$runtime" --setenv="NANO_SERVER_BIN=$runtime/llama-server" \
        --setenv="NANO_CTX=$ctx" --setenv="NANO_THREADS=$threads" --setenv="NANO_UBATCH=$ub" \
        --setenv="NANO_LOAD_MODE=$load" --setenv="NANO_MOE_CACHE_MIB=$cache" --setenv="NANO_MOE_CPU_SHARE=$share" \
        --setenv="NANO_PROMPT_CACHE_DIR=$prompt" /bin/bash "$root/linux-baseline.sh"
fi
echo "requested=$profile"
meta describe "$key"
for ((i=0; i<300; i++)); do
    if ! systemctl --user is-active --quiet "$unit"; then
        journalctl --user -u "$unit" -n 15 --no-pager >&2
        exit 1
    fi
    if curl --noproxy '*' --fail --silent --max-time 2 "$url/health" >/dev/null; then
        meta verify "$key" "$(state)"
        if [[ $lease == yes ]]; then
            flock -s 8
            flock -u 9
            echo NANO_READY
            cat >/dev/null
        fi
        exit 0
    fi
    sleep 2
done
echo "起動待ちタイムアウト。journalctl --user -u $unit を確認してください。" >&2
exit 1
