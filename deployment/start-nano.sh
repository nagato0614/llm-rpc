#!/bin/bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
exec bash "$ROOT/nano-rpc/scripts/start-mac.sh" "$@"
