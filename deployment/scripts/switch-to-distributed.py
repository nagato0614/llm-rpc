#!/usr/bin/env python3
"""Standalone guarded switch; recovers Linux-only Nano if the distributed startup fails."""
from pathlib import Path
import datetime
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parent.parent
CONTROL=[sys.executable,str(ROOT/'scripts/control.py')]
report={'started_at':datetime.datetime.now().astimezone().isoformat(),'target':'Mac Metal + Linux CUDA + Linux CPU'}
reload_current='--reload-current' in sys.argv[1:]
report['reload_current']=reload_current
def save(): (ROOT/'state/switch-result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
def run(args):return subprocess.run(args,check=True)
def interrupted(signum,frame):raise RuntimeError('Switch interrupted by signal '+str(signum))
signal.signal(signal.SIGTERM,interrupted)
save()
try:
    if not (ROOT/'state/models-verified.txt').exists():raise RuntimeError('Model transfer/checksums are not complete')
    if reload_current:
        config=json.loads((ROOT/'state/distributed.json').read_text())
    else:
        run(CONTROL+['rpc-start'])
        run([sys.executable,str(ROOT/'scripts/verify-failclosed.py')])
        proc=subprocess.run([str(ROOT/'build-metal-rpc/bin/llama-server'),'--rpc','127.0.0.1:50052','--list-devices'],capture_output=True,text=True,check=True,timeout=60)
        (ROOT/'logs/distributed-devices.txt').write_text(proc.stdout+proc.stderr)
        names=re.findall(r'^\s*(MTL\d+|RPC\d+):',proc.stdout+proc.stderr,re.M)
        if set(names)!={'MTL0','RPC0','RPC1'}:raise RuntimeError('Expected exactly MTL0, RPC0, RPC1; found '+repr(names))
        config={'devices':'MTL0,RPC0,RPC1','tensor_split':'38,27,35','context':8192,
          'capture_compute':50,'extra_args':['--no-warmup'],
          'mapping':{'MTL0':'Mac Apple M2 Pro','RPC0':'Linux explicit CUDA0','RPC1':'Linux explicit CPU'},
          'source_revision':'cf11ccf42ac683a251039bb1353d98f52855d5b3'}
        (ROOT/'state/distributed.json').write_text(json.dumps(config,indent=2)+'\n')
    run(CONTROL+['distributed-start'])
    until=time.monotonic()+1800;last_print=0
    while time.monotonic()<until:
        data=json.loads((ROOT/'state/server.json').read_text())
        try:os.kill(data['pid'],0)
        except ProcessLookupError:raise RuntimeError('Mac llama-server exited; see '+data['log'])
        swap=subprocess.run(['sysctl','vm.swapusage'],capture_output=True,text=True).stdout
        m=re.search(r'used = ([\d.]+)([MG])',swap)
        used=float(m.group(1))*(1024 if m.group(2)=='G' else 1) if m else 0
        if used>1024:raise RuntimeError('Mac swap exceeded safety limit: '+swap.strip())
        try:
            with urllib.request.urlopen('http://127.0.0.1:18080/health',timeout=2) as response:health=json.load(response)
            if health.get('status')=='ok':
                report.update({'status':'ready','ready_at':datetime.datetime.now().astimezone().isoformat(),'config':config,'server':data})
                save();print('DISTRIBUTED_READY',flush=True);sys.exit(0)
        except Exception:pass
        if time.monotonic()-last_print>30:
            print('Waiting for distributed model load;',swap.strip(),flush=True);last_print=time.monotonic()
        time.sleep(2)
    raise RuntimeError('Distributed startup timed out')
except BaseException as error:
    if isinstance(error,SystemExit) and error.code==0:raise
    report['status']='failed';report['error']=str(error);save()
    print('DISTRIBUTED_FAILED',error,flush=True)
    recovered=subprocess.run(CONTROL+['restore','--context','500000']).returncode==0
    report['recovery_started']=recovered;save()
    if recovered:
        report['recovery_healthy']=subprocess.run(CONTROL+['health','--timeout','600']).returncode==0
        save()
    sys.exit(1)
