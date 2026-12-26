#!/usr/bin/env python3
"""One-command Mac + Linux startup, with a detached worker and guarded recovery."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / 'state/startup.json'
LOCK = ROOT / 'state/startup.lock'
CONTROL = [sys.executable, str(ROOT / 'scripts/control.py')]
SSH = ['ssh', '-i', str(Path.home() / '.ssh/id_ed25519_nano_linux'),
       '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
       '-o', 'ForwardAgent=no', '-o', 'ConnectTimeout=10', 'toru@192.168.1.13']
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def get(path):
    with OPENER.open('http://127.0.0.1:18080' + path, timeout=3) as response:
        return json.load(response)

def run(args):
    subprocess.run(args, check=True)

def remote(args):
    return subprocess.run(SSH + [shlex.join(args)], capture_output=True, text=True, timeout=30)

def save(value):
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(STATE)

def worker(restart):
    with LOCK.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another startup is already running; inspect state/startup.json.', flush=True)
            return 1
        result = {'status': 'running', 'pid': os.getpid(), 'started_at': datetime.datetime.now().astimezone().isoformat()}
        save(result)
        changed = False
        try:
            print('Checking SSH authentication and pinned host key...', flush=True)
            check = remote(['test', '-x', '/home/toru/project/llm/nano-mac-rpc/build-cuda-rpc/bin/ggml-rpc-server'])
            if check.returncode:
                raise RuntimeError('SSH or Linux build preflight failed: ' + check.stderr.strip())
            ready = False
            try:
                server = json.loads((ROOT / 'state/server.json').read_text())
                process = subprocess.run(['ps', '-p', str(server['pid']), '-o', 'command='], capture_output=True, text=True)
                ready = (str(ROOT) in process.stdout and '/bin/llama-server' in process.stdout
                         and get('/health').get('status') == 'ok'
                         and {x['id'] for x in get('/v1/models')['data']} == {'nano-local'})
            except Exception:
                pass
            if ready and not restart:
                rpc = remote(['systemctl', '--user', 'is-active', '--quiet', 'nano-mac-rpc-rpc.service'])
                if rpc.returncode:
                    raise RuntimeError('Mac API responds but Linux RPC is unavailable; inspect logs before --restart')
                result['status'] = 'already-ready'
                save(result)
                print('Mac + Linux Nano is already ready: http://127.0.0.1:18080/v1', flush=True)
                return 0
            # Inspect any live API before stopping our processes, including Linux recovery mode.
            try:
                slots = get('/slots')
            except Exception:
                slots = None
            if slots is not None and any(x.get('is_processing', False) for x in slots):
                raise RuntimeError('Nano is processing a request. Finish/exit its Codex session before restarting.')
            if ready and slots is None:
                raise RuntimeError('Cannot inspect active Nano slots; refusing to interrupt it.')
            for unit in ['mistral-nano.service', 'mistral-nano-api.service']:
                if remote(['systemctl', '--user', 'is-active', '--quiet', unit]).returncode == 0:
                    raise RuntimeError('Original Linux service is active: ' + unit + '; it was left unchanged.')
            if remote(['systemctl', '--user', 'is-active', '--quiet', 'nano-mac-rpc-baseline.service']).returncode == 0:
                check = remote(['python3', '-c', "import json,urllib.request; s=json.load(urllib.request.urlopen('http://127.0.0.1:8080/slots',timeout=3)); raise SystemExit(1 if any(x.get('is_processing',False) for x in s) else 0)"])
                if check.returncode:
                    raise RuntimeError('Linux recovery API is busy or cannot be inspected; it was left running.')
            run([sys.executable, str(ROOT / 'scripts/configure-codex.py')])
            changed = True
            print('Starting Linux CUDA + CPU RPC, SSH tunnel, and Mac Metal server...', flush=True)
            run(CONTROL + ['stop'])
            run(CONTROL + ['rpc-start'])
            run([sys.executable, str(ROOT / 'scripts/switch-to-distributed.py'), '--reload-current'])
            if get('/health').get('status') != 'ok':
                raise RuntimeError('Final Nano health check failed')
            result['status'] = 'ready'
            result['finished_at'] = datetime.datetime.now().astimezone().isoformat()
            save(result)
            print('Mac + Linux Nano ready: http://127.0.0.1:18080/v1', flush=True)
            print('Codex: python3 ' + str(ROOT / 'scripts/codex-nano.py') + ' -C ' + str(ROOT.parent), flush=True)
            return 0
        except BaseException as error:
            result.update(status='failed', error=str(error))
            if changed:
                # The inner guard may already have restored Linux; avoid a second reload.
                restored = remote(['systemctl', '--user', 'is-active', '--quiet', 'nano-mac-rpc-baseline.service']).returncode == 0
                if not restored:
                    restored = subprocess.run(CONTROL + ['restore', '--context', '500000']).returncode == 0
                result['linux_recovery_started'] = restored
                if restored:
                    result['linux_recovery_healthy'] = subprocess.run(CONTROL + ['health', '--timeout', '600']).returncode == 0
            save(result)
            print('STARTUP_FAILED: ' + str(error), flush=True)
            return 1

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restart', action='store_true', help='Reload an idle running stack; exit Nano Codex first.')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.restart)
    log = ROOT / 'logs' / ('startup-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S') + '.log')
    with log.open('ab', buffering=0) as output:
        process = subprocess.Popen([sys.executable, __file__, '--worker'] + (['--restart'] if args.restart else []),
                                   stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True, cwd=ROOT)
    print('Startup log: ' + str(log), flush=True)
    try:
        with log.open() as output:
            while True:
                text = output.read()
                if text:
                    print(text, end='', flush=True)
                if process.poll() is not None:
                    print(output.read(), end='', flush=True)
                    return process.returncode
                time.sleep(.5)
    except KeyboardInterrupt:
        print('\nStartup continues independently. Check ' + str(log), flush=True)
        return 130

if __name__ == '__main__':
    raise SystemExit(main())
