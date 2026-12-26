#!/usr/bin/env python3
"""Exercise Codex itself with Nano stopped; outer OS policy prevents external connections."""
from pathlib import Path
import json
import os
import shutil
import socket
import subprocess
import sys

root=Path(__file__).resolve().parent.parent
with socket.socket() as s:
    if s.connect_ex(('127.0.0.1',18080))==0:raise SystemExit('Stop Nano API before this negative test')
env={key:os.environ[key] for key in ['HOME','USER','LOGNAME','PATH','SHELL','TERM','LANG','LC_ALL','TMPDIR','SSH_AUTH_SOCK'] if key in os.environ}
env['CODEX_HOME']=str(root/'codex-home');env['NO_PROXY']='127.0.0.1,localhost'
command=['/usr/bin/sandbox-exec','-f',str(root/'state/nano-only.sb'),shutil.which('codex'),'exec',
 '--strict-config','--no-subagents','--no-read-memories','--skip-git-repo-check','--json','--color','never',
 '-C',str(root/'agent-tests'),'Reply only OK.']
with (root/'logs/failclosed-codex.jsonl').open('w') as out,(root/'logs/failclosed-codex.stderr').open('w') as err:
    result=subprocess.run(command,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,timeout=60)
events=[]
for line in (root/'logs/failclosed-codex.jsonl').read_text().splitlines():
    try:events.append(json.loads(line))
    except ValueError:pass
report={'exit_code':result.returncode,'failed_events':[d for d in events if d.get('type') in ['error','turn.failed']],
 'model':'nano-local','provider':'local_nano','inherited_auth_environment_variables':[],
 'sole_catalog_model':[x['slug'] for x in json.loads((root/'codex-home/nano-models.json').read_text())['models']]}
report['passed']=result.returncode!=0 and any(d.get('type')=='turn.failed' for d in events)
(root/'state/failclosed-result.json').write_text(json.dumps(report,indent=2)+'\n')
print('CODEX_FAILCLOSED',report['passed'],'EXIT',result.returncode,flush=True)
sys.exit(0 if report['passed'] else 1)
