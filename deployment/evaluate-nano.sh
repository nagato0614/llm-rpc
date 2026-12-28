#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ ! -x "$here/evaluate.sh" ]]; then
    if [[ $(uname -s) == Darwin ]]; then
        here="$here/nano-rpc/src-cache/deployment"
    else
        here="$here/nano-mac-rpc/src-cache/deployment"
    fi
fi
exec "$here/evaluate.sh" "$@"
