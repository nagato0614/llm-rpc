#!/usr/bin/env python3
"""Record a matched benchmark plus local/remote telemetry. No model routing or fallback."""
from pathlib import Path
import argparse
import datetime
import json
import re
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent.parent
REMOTE='/home/toru/project/llm/nano-mac-rpc'
SSH=['ssh','-i',str(Path.home()/'.ssh/id_ed25519_nano_linux'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ForwardAgent=no']
HOST='toru@192.168.1.13'
parser=argparse.ArgumentParser();parser.add_argument('condition');parser.add_argument('--long',action='store_true');parser.add_argument('--only-long',action='store_true');parser.add_argument('--runs',type=int,default=3);args=parser.parse_args()
stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S');name='telemetry-'+args.condition+'-'+stamp
folder=ROOT/'logs'/name;folder.mkdir()
remote_log=REMOTE+'/logs/'+name+'.jsonl'
mac=subprocess.Popen([sys.executable,str(ROOT/'scripts/telemetry.py'),'--seconds','3600','--output',str(folder/'mac.jsonl')],stdin=subprocess.DEVNULL)
try:
    cmd=['systemd-run','--user','--unit='+name,'--collect','--service-type=exec','python3',REMOTE+'/telemetry.py','--seconds','3600','--output',remote_log]
    import shlex
    subprocess.run(SSH+[HOST,shlex.join(cmd)],check=True)
    time.sleep(2)
    command=[sys.executable,str(ROOT/'scripts/benchmark.py'),args.condition,'--runs',str(args.runs),'--max-tokens','128']+(['--only-long'] if args.only_long else ['--long'] if args.long else [])
    result=subprocess.Popen(command)
    while result.poll() is None:
        if not args.condition.startswith('linux'):
            swap=subprocess.run(['sysctl','vm.swapusage'],capture_output=True,text=True).stdout
            match=re.search(r'used = ([\d.]+)([MG])',swap)
            used=float(match.group(1))*(1024 if match.group(2)=='G' else 1) if match else 0
            if used>1024:
                (folder/'guard-error.txt').write_text('Mac swap exceeded 1024 MiB: '+swap)
                result.terminate();result.wait(timeout=20)
                break
        time.sleep(1)
finally:
    mac.terminate()
    try:mac.wait(timeout=10)
    except subprocess.TimeoutExpired:mac.kill();mac.wait()
    subprocess.run(SSH+[HOST,'systemctl --user stop '+name+'.service'],check=False)
    subprocess.run(['scp','-i',str(Path.home()/'.ssh/id_ed25519_nano_linux'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',HOST+':'+remote_log,str(folder/'linux.jsonl')],check=True)
print('TELEMETRY',folder)
sys.exit(result.returncode)
