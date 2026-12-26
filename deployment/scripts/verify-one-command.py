#!/usr/bin/env python3
"""Serialize the real one-command restart check after the operational trials."""
from pathlib import Path
import datetime
import json
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
state = {'status': 'waiting', 'started_at': datetime.datetime.now().astimezone().isoformat()}
def save():
    path = ROOT / 'state/one-command-result.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)
save()
try:
    while True:
        result = json.loads((ROOT / 'state/operational-result.json').read_text())
        if result['status'] == 'failed':
            raise RuntimeError('Operational validation failed; keeping its recovery state')
        if result['status'] == 'complete':
            break
        time.sleep(3)
    state['status'] = 'running'; save()
    start = time.perf_counter()
    subprocess.run([str(ROOT.parent / 'start-nano.sh'), '--restart'], check=True, cwd='/tmp')
    state['restart_elapsed_s'] = time.perf_counter() - start
    state['server'] = json.loads((ROOT / 'state/server.json').read_text()); save()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open('http://127.0.0.1:18080/slots', timeout=5) as response:
        state['slots'] = json.load(response)
    request = urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',
        data=json.dumps({'model': 'nano-local', 'messages': [{'role': 'user', 'content': 'Reply with READY only.'}],
                         'max_tokens': 128, 'temperature': 0, 'reasoning_effort': 'low'}).encode(),
        headers={'Content-Type': 'application/json'})
    with opener.open(request, timeout=300) as response:
        state['generation'] = json.load(response)
    start = time.perf_counter()
    subprocess.run([str(ROOT.parent / 'start-nano.sh')], check=True, cwd='/tmp')
    state['already_ready_elapsed_s'] = time.perf_counter() - start
    if json.loads((ROOT / 'state/server.json').read_text())['pid'] != state['server']['pid']:
        raise RuntimeError('An already-ready startup unexpectedly restarted the server')
    state['status'] = 'complete'
    state['finished_at'] = datetime.datetime.now().astimezone().isoformat(); save()
    print('ONE_COMMAND_STARTUP_VERIFIED', flush=True)
except BaseException as error:
    state.update(status='failed', error=str(error)); save()
    raise
