#!/usr/bin/env bash
# Repository entry point. Install scripts/start-nano-fast.sh beside nano-profiles.py.
exec bash "$(dirname "$0")/scripts/start-nano-fast.sh" "$@"
