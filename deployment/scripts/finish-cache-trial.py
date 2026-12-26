#!/usr/bin/env python3
"""Leave the fastest validated trial running with the ordinary Mac startup command."""
from pathlib import Path
import datetime
import json
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
result = {'status':'waiting','started_at':datetime.datetime.now().astimezone().isoformat()}
def save():
    path=ROOT/'state/cache-selection.json';temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');temp.replace(path)
def speed(condition):
    path=sorted((ROOT/'logs').glob('benchmark-'+condition+'-*/summary.json'))[-1]
    rows=json.loads(path.read_text())
    if len(rows)!=6 or any('error' in x for x in rows):raise RuntimeError('Incomplete trial benchmark: '+condition)
    return statistics.median(x['timings']['predicted_per_second'] for x in rows)
save()
try:
    while True:
        try:trial=json.loads((ROOT/'state/cache-trial-result.json').read_text())
        except (OSError,ValueError):time.sleep(3);continue
        if trial['status']=='failed':
            if 'previous_mac_restored' not in trial:time.sleep(3);continue
            result.update(status='trial-failed',trial=trial);save();raise SystemExit(1)
        if trial['status']=='validated':break
        time.sleep(3)
    speeds={x:speed(x) for x in ['rpcfix-no-cache','rpc-moe-cache']}
    selected=max(speeds,key=speeds.get)
    filename='mac-host-cache-trial.json' if selected=='rpc-moe-cache' else 'mac-host-rpcfix-no-cache-trial.json'
    cfg=json.loads((ROOT/'configs'/filename).read_text())
    cfg.update(context=65536,verbose=False,rpc_debug_level=0,client_rpc_debug_level=0)
    cfg['extra_args']=[x for x in cfg['extra_args'] if x!='--no-warmup']
    preset=ROOT/'configs/mac-host-cache-selected.json';preset.write_text(json.dumps(cfg,indent=2)+'\n')
    (ROOT/'state/distributed.json').write_text(preset.read_text())
    result.update(status='starting',speeds=speeds,selected=selected,config=cfg);save()
    subprocess.run([str(ROOT.parent/'start-nano.sh'),'--restart'],check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/measure-condition.py'),'cache-selected-operational','--runs','1'],check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/test-codex.py'),'cache-selected-operational','--runs','1'],check=True)
    folder=sorted((ROOT/'logs').glob('codex-edit-cache-selected-operational-*'))[-1]
    tests=json.loads((folder/'summary.json').read_text())
    if not tests or not all(x['success'] for x in tests):raise RuntimeError('Final Nano Codex task failed')
    result.update(status='complete',tests=tests,finished_at=datetime.datetime.now().astimezone().isoformat());save()
    print('CACHE_SELECTION_READY',selected,flush=True)
except SystemExit:
    raise
except BaseException as error:
    result.update(status='failed',error=str(error));save()
    (ROOT/'state/distributed.json').write_text((ROOT/'configs/mac-host-before-cache.json').read_text())
    result['previous_mac_restored']=subprocess.run([str(ROOT.parent/'start-nano.sh'),'--restart']).returncode==0;save()
    raise
