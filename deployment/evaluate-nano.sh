#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ ! -f "$here/nano-eval/evaluate.py" ]]; then
    if [[ $(uname -s) == Darwin ]]; then
        here="$here/nano-rpc/src-cache/deployment"
    else
        here="$here/nano-mac-rpc/src-cache/deployment"
    fi
fi
local_run=no
export_history=no
session_id=""
previous=""
for arg in "$@"; do
    if [[ $previous == --analyze-session && $arg != -* ]]; then session_id=$arg; fi
    previous=$arg
    case "$arg" in --full|--resume|--analyze-session|--replay) export_history=yes ;; esac
    case "$arg" in --self-test|--explain|--dry-run|--help|-h) local_run=yes ;; esac
done
if [[ $(uname -s) == Darwin && $local_run == no ]]; then
    remote='cd ~/project/llm/nano-mac-rpc/src-cache/deployment && exec bash evaluate-nano.sh'
    for arg in "$@"; do
        printf -v quoted '%q' "$arg"
        remote+=" $quoted"
    done
    if [[ $export_history == yes ]]; then
        session=$(mktemp)
        trap 'rm -f "$session"' EXIT
        if (cd "$here/nano-eval" && python3 -c 'import full,json,sys;print(json.dumps(full.export_session(sys.argv[1] or None)))' "$session_id") > "$session"; then
            remote+=" --receive-history"
            exec < "$session"
        fi
    fi
    ssh -i "$HOME/.ssh/id_ed25519_nano_linux" -o IdentitiesOnly=yes -o BatchMode=yes \
        -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ConnectTimeout=10 toru@192.168.1.13 "$remote"
    exit $?
fi
exec python3 "$here/nano-eval/evaluate.py" "$@"
