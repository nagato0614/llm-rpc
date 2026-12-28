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
if [[ $(uname -s) == Linux ]]; then
    exec python3 "$here/nano-eval/evaluate.py" "$@"
fi
if [[ $(uname -s) != Darwin ]]; then
    echo "Linux or macOS required" >&2
    exit 2
fi
export_history=no
session_id=""
previous=""
for arg in "$@"; do
    if [[ $previous == --analyze-session && $arg != -* ]]; then session_id=$arg; fi
    previous=$arg
    case "$arg" in --full|--resume|--analyze-session|--replay) export_history=yes ;; esac
done
# Planning and tests also run on Linux, without exporting Mac history.
for arg in "$@"; do
    case "$arg" in
        --cleanup|--dry-run|--help|-h|--explain|--self-test|--standard|--release) export_history=no ;;
    esac
done

remote='cd ~/project/llm/nano-mac-rpc/src-cache/deployment && exec ./evaluate.sh'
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
