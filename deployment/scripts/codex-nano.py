#!/usr/bin/env python3
"""Run Codex with Nano only, an isolated home, and no inherited API credentials."""
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request

root=Path(__file__).resolve().parent.parent
blocked=["--cloud","--remote","--remote-auth-token-env","--model","-m","--oss","--local-provider",
         "--ignore-user-config","--profile","-p","--config","-c","--enable","--effort","--approve-for-me"]
for arg in sys.argv[1:]:
    if any(arg==key or arg.startswith(key+"=") for key in blocked):
        raise SystemExit("Nano-only launcher rejects configuration/provider override: "+arg)
try:
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:18080/health",timeout=3) as response:
        if json.load(response).get("status")!="ok":raise ValueError("Nano is not ready")
    with opener.open("http://127.0.0.1:18080/v1/models",timeout=3) as response:
        names={x['id'] for x in json.load(response)['data']}
    if names!={"nano-local"}:raise ValueError("Unexpected models: "+repr(names))
except Exception as error:
    raise SystemExit("Nano unavailable; no fallback is permitted: "+str(error))
exe=shutil.which("codex")
if not exe:raise SystemExit("codex is not installed")
env={key:os.environ[key] for key in ["HOME","USER","LOGNAME","PATH","SHELL","TERM","LANG","LC_ALL","TMPDIR","SSH_AUTH_SOCK"] if key in os.environ}
env['CODEX_HOME']=str(root/'codex-home')
env['NO_PROXY']='127.0.0.1,localhost'
env['no_proxy']=env['NO_PROXY']
sandbox='/usr/bin/sandbox-exec'
if not Path(sandbox).is_file():raise SystemExit('Required loopback-only process sandbox is unavailable')
os.execve(sandbox,[sandbox,'-f',str(root/'state/nano-only.sb'),exe]+sys.argv[1:],env)
