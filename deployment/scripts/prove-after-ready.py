#!/usr/bin/env python3
"""Wait for the guarded switch, then measure real generation with both GPU telemetry streams."""
from pathlib import Path
import json
import subprocess
import sys
import time

root=Path(__file__).resolve().parent.parent
while True:
    p=root/'state/switch-result.json'
    if p.exists():
        state=json.loads(p.read_text())
        if state.get('status')=='failed':raise SystemExit('Distributed switch failed; see state/switch-result.json')
        if state.get('status')=='ready':break
    time.sleep(2)
print('Starting actual distributed generation proof',flush=True)
result=subprocess.run([sys.executable,str(root/'scripts/measure-condition.py'),'distributed-proof','--runs','1'])
if result.returncode:
    print('Distributed generation failed; recovering Linux-only Nano',flush=True)
    subprocess.run([sys.executable,str(root/'scripts/control.py'),'restore','--context','500000'],check=False)
    subprocess.run([sys.executable,str(root/'scripts/control.py'),'health','--timeout','600'],check=False)
    raise SystemExit(1)
print('Distributed generation proof requests completed; inspect execution evidence before accepting',flush=True)
