#!/usr/bin/env python3
"""Exercise the provided Nano through the current loopback API and inspect fixed-expert traces."""
import argparse
import datetime
import json
import math
from pathlib import Path
import re
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
URL = 'http://127.0.0.1:18080'


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data=data, headers={'Content-Type': 'application/json'})
    with OPENER.open(req, timeout=600) as response:
        return json.load(response)


def finite(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(x) for x in value.values())
    if isinstance(value, list):
        return all(finite(x) for x in value)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--long', action='store_true')
    parser.add_argument('--mode', choices=['parallel', 'serial', 'verify'], default='parallel')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.label) or not 1 <= args.runs <= 10 or not 1 <= args.tokens <= 128:
        parser.error('invalid label, runs or tokens')
    models = request('/v1/models')
    if {row['id'] for row in models['data']} != {'nano-local'}:
        raise RuntimeError('The API must expose only the provided Nano')
    server = json.loads((ROOT / 'state/server.json').read_text())
    log = Path(server['log'])
    startup = log.read_text(errors='replace')
    if not re.search(r'nano_expert_parallel: enabled layer=3 mode=(parallel|serial)', startup):
        raise RuntimeError('The requested fixed-expert mode is not enabled')
    offset = log.stat().st_size
    folder = ROOT / 'logs' / ('expert-' + args.label + '-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    folder.mkdir()
    summary = {'status': 'running', 'mode': args.mode, 'server': server, 'rows': []}
    summary_path = folder / 'summary.json'
    prompt = 'Write a Python function that merges overlapping integer intervals. Explain the algorithm and give three edge cases. Do not use tools.'
    if args.long:
        source = '\n'.join('record %04d: sensor alpha=17 beta=23 gamma=41 delta=59; status normal.' % i for i in range(360))
        prompt = source + '\nSummarize the records and write a Python function to validate their structure. Do not use tools.'
    try:
        for run in range(args.runs):
            body = {'model': 'nano-local', 'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': args.tokens, 'temperature': 0, 'seed': 42, 'reasoning_effort': 'low',
                'cache_prompt': False, 'logprobs': True, 'top_logprobs': 5}
            begin = time.monotonic_ns()
            response = request('/v1/chat/completions', body)
            end = time.monotonic_ns()
            (folder / f'response-{run + 1}.json').write_text(json.dumps(response, ensure_ascii=False, indent=2) + '\n')
            if not finite(response) or response.get('usage', {}).get('completion_tokens', 0) <= 0:
                raise RuntimeError('Non-finite output or no generated tokens')
            row = {'run': run + 1, 'begin_ns': begin, 'end_ns': end, 'elapsed_s': (end - begin)/1e9,
                   'usage': response.get('usage'), 'timings': response.get('timings'),
                   'message': response['choices'][0]['message']}
            summary['rows'].append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'message'}, ensure_ascii=False), flush=True)
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        with log.open('rb') as stream:
            stream.seek(offset)
            trace = stream.read().decode(errors='replace')
        (folder / 'expert-trace.log').write_text(trace)
        launches = re.findall(r'nano_expert_parallel: request=(\d+) layer=3 launch_us=(\d+) counts=(\d+)/(\d+)/(\d+) tokens=(\d+) mode=(parallel|serial|verify)', trace)
        joins = re.findall(r'nano_expert_parallel: request=(\d+) join_us=(\d+)', trace)
        if not launches or {x[0] for x in launches} != {x[0] for x in joins}:
            raise RuntimeError('Missing fixed-expert launches or joins')
        if not all(sum(map(int, row[2:5])) == 10*int(row[5]) and row[6] == args.mode for row in launches):
            raise RuntimeError('Expert ownership lost or duplicated an ID')
        checks = re.findall(r'verify_rel_l2=([0-9.eE+-]+) verify_max_abs=([0-9.eE+-]+)', trace)
        summary.update(status='passed', launches=len(launches),
                       both_gpu_selected=sum(int(row[2]) > 0 and int(row[3]) > 0 for row in launches),
                       reference_checks=len(checks),
                       max_reference_rel_l2=max((float(x[0]) for x in checks), default=None))
    except BaseException as error:
        summary.update(status='failed', error=str(error))
        raise
    finally:
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        print('RESULTS', folder, flush=True)


if __name__ == '__main__':
    main()
