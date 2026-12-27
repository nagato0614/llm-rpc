#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
lab=${1:?private directory containing hook.so and probe}
phase=${2:?phase}
run() { python3 "$here/baseline.py" "$lab" "$@"; }
case "$phase" in
    quality)
        for p in A B C D B16 C32; do
            if [[ $p != B16 && $p != C32 ]]; then run "$p" speed 256 512 1; fi
            run "$p" quality 8192 512 1
            run "$p" quality 8192 512 2
        done
        ;;
    history)
        for p in A B; do
            run "$p" history 8192 512 1
            run "$p" history 8192 512 2
        done
        ;;
    calibration)
        for p in C D; do
            run "$p" short 8192 1024 1
            run "$p" hook 8192 1024 1
        done
        ;;
    long)
        for pair in C1 D1 D2 C2 C3 D3; do
            run "${pair:0:1}" speed 100000 2048 "${pair:1}"
        done
        ;;
    selected)
        p=${3:?selected measured profile}
        for i in 1 2 3; do run "$p" speed 250000 2048 "$i"; done
        run "$p" short 250000 2048 1
        for n in 256 8192 100000 250000; do run "$p" speed "$n" 1 1; done
        run "$p" warm 8192 1 1
        run "$p" speed 8192 2048 1
        run "$p" speed 100000 16384 1
        run "$p" inputs 8192 1 1
        run "$p" content 8192 1024 1
        for n in 1000 4000 16000; do run "$p" work 8192 "$n" 1; done
        ;;
    full)
        p=${3:?selected measured profile}
        test -f "$lab/$p-work-8192-16000-1/result.json"
        run "$p" work 8192 100000 1
        ;;
    long-quality)
        bash "$here/run-baseline.sh" "$lab" history
        candidates=(A "${3:?selected measured profile}")
        if python3 - "$lab" <<'PYTEST'
from pathlib import Path
import json,sys
root = Path(sys.argv[1])
for mode in ("quality","history"):
    for n in (256,8192):
        for ref in ("A","B"):
            path = root/f"B-{mode}-8192-512-2"/f"{n}-{ref}.json"
            if not json.loads(path.read_text())["pass"]:
                sys.exit(1)
PYTEST
        then candidates+=(B); fi
        for p in "${candidates[@]}"; do
            run "$p" quality 100000 512 1
            run "$p" quality 100000 512 2
        done
        ;;
    *) exit 2 ;;
esac
