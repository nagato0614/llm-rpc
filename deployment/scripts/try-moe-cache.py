#!/usr/bin/env python3
"""Run the cache trial independently and restore the previous Mac stack on failure."""
from pathlib import Path
import base64
import datetime
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
CONTROL = [sys.executable, str(ROOT / 'scripts/control.py')]
SSH = ['ssh', '-i', str(Path.home() / '.ssh/id_ed25519_nano_linux'), '-o', 'IdentitiesOnly=yes',
       '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ForwardAgent=no']
HOST = 'toru@192.168.1.13'
REMOTE = '/home/toru/project/llm/nano-mac-rpc'
result = {'status': 'running', 'started_at': datetime.datetime.now().astimezone().isoformat(), 'phases': []}
def save():
    path = ROOT / 'state/cache-trial-result.json'; temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n'); temp.replace(path)
def run(name, args):
    result['phase'] = name; save(); print('PHASE', name, flush=True)
    start = time.perf_counter(); subprocess.run(args, check=True)
    result['phases'].append({'name': name, 'elapsed_s': time.perf_counter() - start}); save()
def remote(args):
    return SSH + [HOST, shlex.join(args)]
def activate(config):
    (ROOT / 'state/distributed.json').write_text((ROOT / 'configs' / config).read_text())
    run('start-' + config, [str(ROOT.parent / 'start-nano.sh'), '--restart'])
def get(path):
    with urllib.request.urlopen('http://127.0.0.1:18080' + path, timeout=5) as response:
        return json.load(response)
save()
try:
    # Wait for both requested Linux targets, not just the first executable.
    while True:
        probe = subprocess.run(remote(['python3', '-c', "from pathlib import Path; p=Path('"+REMOTE+"/logs/build-linux-cache.log'); s=p.read_text() if p.exists() else ''; raise SystemExit(0 if 'Built target test-backend-ops' in s else 1)"]), capture_output=True)
        if probe.returncode == 0: break
        active = subprocess.run(remote(['systemctl', '--user', 'is-active', '--quiet', 'nano-mac-rpc-cache-build.service']))
        if active.returncode != 0: raise RuntimeError('Linux cache build did not finish successfully')
        time.sleep(10)
    run('smoke-rpc-start', remote(['systemd-run', '--user', '--unit=nano-mac-rpc-cache-smoke', '--collect', '--service-type=exec',
        '--setenv=GGML_RPC_DEBUG=2', '--property=StandardOutput=append:'+REMOTE+'/logs/cache-smoke.log', '--property=StandardError=inherit',
        REMOTE+'/build-cuda-rpc-cache/bin/ggml-rpc-server', '--host', '127.0.0.1', '--port', '50054', '--device', 'CUDA0,CPU', '--threads', '8']))
    tunnel = subprocess.Popen(SSH + ['-N', '-o', 'ExitOnForwardFailure=yes', '-L', '127.0.0.1:50054:127.0.0.1:50054', HOST], stdin=subprocess.DEVNULL)
    try:
        time.sleep(2)
        run('rpc-copy-correctness', [str(ROOT / 'build-metal-rpc-cache/bin/test-rpc-cache-transfer'), '127.0.0.1:50054'])
    finally:
        tunnel.terminate(); tunnel.wait(timeout=15)
        subprocess.run(remote(['systemctl', '--user', 'stop', 'nano-mac-rpc-cache-smoke.service']))
    # A patched run without cache separates transfer changes from cache changes.
    activate('mac-host-rpcfix-no-cache-trial.json')
    run('rpcfix-benchmark', [sys.executable, str(ROOT/'scripts/measure-condition.py'), 'rpcfix-no-cache', '--runs', '3'])
    activate('mac-host-cache-trial.json')
    data = json.loads((ROOT/'state/server.json').read_text()); result['cache_server'] = data; save()
    log = Path(data['log']).read_text(errors='replace')
    if 'MoE cache size' not in log or 'no layer has all of its experts' in log:
        raise RuntimeError('MoE cache did not initialize')
    run('cache-benchmark', [sys.executable, str(ROOT/'scripts/measure-condition.py'), 'rpc-moe-cache', '--runs', '3'])
    run('cache-codex', [sys.executable, str(ROOT/'scripts/test-codex.py'), 'rpc-moe-cache', '--runs', '1'])
    folder = sorted((ROOT/'logs').glob('codex-edit-rpc-moe-cache-*'))[-1]
    tests = json.loads((folder/'summary.json').read_text()); result['codex'] = tests; save()
    if not tests or not all(x['success'] for x in tests): raise RuntimeError('Cached Nano Codex edit/test failed')
    image = base64.b64encode((ROOT/'state/vision-test.png').read_bytes()).decode()
    request = urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions', data=json.dumps({
        'model':'nano-local', 'messages':[{'role':'user','content':[{'type':'text','text':'Describe the shapes and colors from left to right in one short sentence.'},
        {'type':'image_url','image_url':{'url':'data:image/png;base64,'+image}}]}], 'max_tokens':128, 'temperature':0, 'reasoning_effort':'low'}).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=300) as response: vision = json.load(response)
    (ROOT/'logs/vision-rpc-moe-cache.json').write_text(json.dumps(vision, indent=2)+'\n')
    text = vision['choices'][0]['message'].get('content',''); result['vision'] = text; save()
    if not all(word in text.lower() for word in ['red', 'blue', 'circle', 'square']): raise RuntimeError('Cached image input failed')
    result['slots'] = get('/slots')
    run('flush-cache-stats', CONTROL + ['server-stop'])
    result['cache_stats'] = [line for line in Path(data['log']).read_text(errors='replace').splitlines() if 'llama_moe_cache:' in line]
    result['status'] = 'validated'; result['finished_at'] = datetime.datetime.now().astimezone().isoformat(); save()
    print('CACHE_TRIAL_VALIDATED; awaiting performance selection, server stopped, RPC weights retained', flush=True)
except BaseException as error:
    result.update(status='failed', error=str(error)); save(); print('CACHE_TRIAL_FAILED', error, flush=True)
    (ROOT/'state/distributed.json').write_text((ROOT/'configs/mac-host-before-cache.json').read_text())
    result['previous_mac_restored'] = subprocess.run([str(ROOT.parent/'start-nano.sh'), '--restart']).returncode == 0; save()
    sys.exit(1)
