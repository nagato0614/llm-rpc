#!/usr/bin/env python3
"""Standalone distributed benchmark, real Codex tasks and vision tests, with recovery on failure."""
from pathlib import Path
import base64
import argparse
import datetime
import json
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser();parser.add_argument('--condition',default='distributed');parser.add_argument('--skip-proof',action='store_true');parser.add_argument('--only-long',action='store_true');args=parser.parse_args()
LABEL=args.condition
report={'started_at':datetime.datetime.now().astimezone().isoformat(),'status':'running','condition':LABEL,'phases':[]}
def save():
    p=ROOT/'state'/(LABEL+'-validation.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def phase(name,args):
    report['phase']=name;save();print('PHASE',name,flush=True)
    start=time.perf_counter();subprocess.run(args,check=True)
    report['phases'].append({'name':name,'elapsed_s':time.perf_counter()-start});save()
def vision_matches(text):
    text=(text or '').lower()
    return 'red' in text and 'blue' in text and any(x in text for x in ['circle','disc','disk']) and any(x in text for x in ['square','rectangle']) and text.index('red')<text.index('blue')
save()
try:
    while True:
        try:s=json.loads((ROOT/'state/switch-result.json').read_text())
        except (OSError,ValueError):time.sleep(2);continue
        if s.get('status')=='failed':raise RuntimeError('Distributed startup failed')
        if s.get('status')=='ready':break
        time.sleep(2)
    report['config']=json.loads((ROOT/'state/distributed.json').read_text());save()
    if not args.skip_proof:phase('optimized-generation-proof',[sys.executable,str(ROOT/'scripts/measure-condition.py'),LABEL+'-optimized-proof','--runs','1'])
    phase('matched-benchmarks',[sys.executable,str(ROOT/'scripts/measure-condition.py'),LABEL]+(['--only-long'] if args.only_long else ['--long']))
    phase('codex-edit-tests',[sys.executable,str(ROOT/'scripts/test-codex.py'),LABEL,'--runs','3'])
    folder=sorted((ROOT/'logs').glob('codex-edit-'+LABEL+'-*'))[-1]
    rows=json.loads((folder/'summary.json').read_text())
    if len(rows)!=3 or not all(x['success'] for x in rows):raise RuntimeError('A distributed Codex edit/test task failed')
    report['phase']='vision-api';save()
    data=base64.b64encode((ROOT/'state/vision-test.png').read_bytes()).decode()
    payload={'model':'nano-local','messages':[{'role':'user','content':[{'type':'text','text':'Describe the shapes and colors in this image from left to right. Answer in one short sentence.'},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+data}}]}],'temperature':0,'max_tokens':128,'reasoning_effort':'low'}
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    start=time.perf_counter()
    with urllib.request.urlopen(req,timeout=1200) as response:result=json.load(response)
    result['elapsed_s']=time.perf_counter()-start
    (ROOT/'logs'/('vision-'+LABEL+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    text=result['choices'][0]['message'].get('content')
    report['vision_api']={'text':text,'elapsed_s':result['elapsed_s'],'passed':vision_matches(text)};save()
    if not report['vision_api']['passed']:raise RuntimeError('Vision API response did not identify the fixture')
    report['phase']='vision-codex';save()
    command=[sys.executable,str(ROOT/'scripts/codex-nano.py'),'exec','--strict-config','--no-subagents','--no-read-memories','--skip-git-repo-check','--color','never','--json',
      '-C',str(ROOT/'agent-tests'),'-i',str(ROOT/'state/vision-test.png'),'-o',str(ROOT/'logs'/('codex-vision-'+LABEL+'-final.txt')),
      'Describe the shapes and colors in the attached image from left to right. Answer in one short sentence; do not use tools.']
    start=time.perf_counter()
    with (ROOT/'logs'/('codex-vision-'+LABEL+'.jsonl')).open('w') as out,(ROOT/'logs'/('codex-vision-'+LABEL+'.stderr')).open('w') as err:
        subprocess.run(command,stdin=subprocess.DEVNULL,stdout=out,stderr=err,check=True,timeout=1200)
    text=(ROOT/'logs'/('codex-vision-'+LABEL+'-final.txt')).read_text()
    report['vision_codex']={'text':text,'elapsed_s':time.perf_counter()-start,'passed':vision_matches(text)};save()
    if not report['vision_codex']['passed']:raise RuntimeError('Codex vision response did not identify the fixture')
    report.update({'status':'complete','finished_at':datetime.datetime.now().astimezone().isoformat()});save()
    print('DISTRIBUTED_VALIDATION_COMPLETE',flush=True)
except BaseException as error:
    report.update({'status':'failed','error':str(error)});save()
    print('VALIDATION_FAILED',error,flush=True)
    restored=subprocess.run([sys.executable,str(ROOT/'scripts/control.py'),'restore','--context','500000']).returncode==0
    report['recovery_started']=restored;save()
    if restored:report['recovery_healthy']=subprocess.run([sys.executable,str(ROOT/'scripts/control.py'),'health','--timeout','600']).returncode==0;save()
    sys.exit(1)
