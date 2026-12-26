#!/usr/bin/env python3
"""Bound the Mac/Linux monotonic clock offset through an existing pinned LAN SSH connection."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
SSH = ['ssh', '-i', str(Path.home() / '.ssh/id_ed25519_nano_linux'), '-o', 'IdentitiesOnly=yes',
       '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ForwardAgent=no', 'toru@192.168.1.13']
remote = 'import sys,time\nfor line in sys.stdin:\n print(time.clock_gettime_ns(time.CLOCK_MONOTONIC),flush=True)\n'
process = subprocess.Popen(SSH + [shlex.join(['python3', '-u', '-c', remote])],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
rows = []
try:
    for _ in range(64):
        before = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        process.stdin.write('ping\n')
        process.stdin.flush()
        line = process.stdout.readline()
        after = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        if not line:
            raise RuntimeError('clock probe disconnected')
        linux = int(line)
        rows.append({'mac_before_ns': before, 'linux_ns': linux, 'mac_after_ns': after,
                     'offset_min_ns': before - linux, 'offset_max_ns': after - linux})
finally:
    process.stdin.close()
    process.wait(timeout=15)
if process.returncode:
    raise RuntimeError('clock probe failed')
lo = max(row['offset_min_ns'] for row in rows)
hi = min(row['offset_max_ns'] for row in rows)
if lo > hi:
    raise RuntimeError('clock bounds do not intersect')
result = {'clock': 'CLOCK_MONOTONIC', 'mac_minus_linux_ns': (lo + hi)/2, 'uncertainty_ns': (hi - lo)/2, 'samples': rows}
out = ROOT / 'logs' / ('expert-clock-' + str(time.time_ns()) + '.json')
out.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'path': str(out), 'mac_minus_linux_ns': result['mac_minus_linux_ns'],
                  'uncertainty_ns': result['uncertainty_ns']}))
