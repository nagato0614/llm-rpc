#!/usr/bin/env python3
"""Wait for the eight-thread validation, then compare a lower CPU thread count."""
from pathlib import Path
import json
import subprocess
import sys
import time

root=Path(__file__).resolve().parent.parent
while True:
    state=json.loads((root/'state/distributed-validation.json').read_text())
    if state.get('status')=='failed':raise SystemExit('Eight-thread validation failed; leaving recovery unchanged')
    if state.get('status')=='complete':break
    time.sleep(5)
cfg=json.loads((root/'state/distributed.json').read_text());cfg['rpc_threads']=8
(root/'state/distributed-8threads.json').write_text(json.dumps(cfg,indent=2)+'\n')
(root/'state/switch-optimized-result.json').write_text((root/'state/switch-result.json').read_text())
try:
    subprocess.run([sys.executable,str(root/'scripts/control.py'),'stop'],check=True)
    cfg['rpc_threads']=4
    (root/'state/distributed.json').write_text(json.dumps(cfg,indent=2)+'\n')
    subprocess.run([sys.executable,str(root/'scripts/control.py'),'rpc-start'],check=True)
    subprocess.run([sys.executable,str(root/'scripts/switch-to-distributed.py'),'--reload-current'],check=True)
    subprocess.run([sys.executable,str(root/'scripts/measure-condition.py'),'distributed4-warmup','--runs','1'],check=True)
    subprocess.run([sys.executable,str(root/'scripts/measure-condition.py'),'distributed4-short','--runs','3'],check=True)
    (root/'state/cpu4-short-complete.txt').write_text('completed\n')
    print('CPU4_SHORT_COMPARISON_COMPLETE',flush=True)
except BaseException as error:
    (root/'state/cpu4-error.txt').write_text(str(error))
    subprocess.run([sys.executable,str(root/'scripts/control.py'),'restore','--context','500000'],check=False)
    subprocess.run([sys.executable,str(root/'scripts/control.py'),'health','--timeout','600'],check=False)
    raise
