#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
host=toru@192.168.1.13
remote=project/llm/nano-short-v1
opts=(-i "$HOME/.ssh/id_ed25519_nano_linux" -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
for a in "$@"; do [[ $a =~ ^[A-Za-z0-9_,-]+$ ]] || exit 2; done
[[ $# -gt 0 ]] || exit 2
ssh "${opts[@]}" "$host" "umask 077; mkdir -p $remote"
copy=(rsync -a -e "ssh ${opts[*]}")
if [[ $1 != --regrade ]]; then
    python3 cases.py
    if [[ -f references.json ]]; then
        "${copy[@]}" references.json "$host:$remote/"
    fi
    grep -qx 'profile=stable' ../start-codex-nano.sh
    "${copy[@]}" *.py profiles.json sources.json build.sh ../start-codex-nano.sh data/bank.json "$host:$remote/"
else
    "${copy[@]}" grade.py report.py policy.py profiles.py main.py test_management.py "$host:$remote/"
fi
if [[ $1 != --self-test && $1 != --regrade ]]; then
    ssh "${opts[@]}" "$host" "set -e; cd $remote; test -x build/bin/llama-server || bash build.sh; test -f e2f8b3eb1d314860db3509c6a6c977b164a671c410b29bfc89219eac70405f2e/libllama-server-impl.so || python3 relink.py"
fi
if [[ $1 != --self-test ]]; then
    mkdir -p runs
    collect_runs() {
        "${copy[@]}" "$host:$remote/runs/" runs/
    }
    trap collect_runs EXIT
fi
ssh "${opts[@]}" "$host" "cd $remote && umask 077 && exec python3 -u main.py $*"
