#!/usr/bin/env python3
"""After all trials finish, exercise Linux recovery, then leave the Mac-hosted Nano ready."""
from pathlib import Path
import datetime
import json
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parent.parent
CONTROL=[sys.executable,str(ROOT/'scripts/control.py')]
report={'started_at':datetime.datetime.now().astimezone().isoformat(),'status':'waiting','phases':[]}
def save():
    p=ROOT/'state/operational-result.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def run(name,args):
    report['phase']=name;save();print('PHASE',name,flush=True)
    start=time.perf_counter();subprocess.run(args,check=True)
    report['phases'].append({'name':name,'elapsed_s':time.perf_counter()-start});save()
def get(path):
    with urllib.request.urlopen('http://127.0.0.1:18080'+path,timeout=10) as response:return json.load(response)
def post(path,payload):
    request=urllib.request.Request('http://127.0.0.1:18080'+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=600) as response:return json.load(response)
save()
try:
    while True:
        try:state=json.loads((ROOT/'state/distributed4-validation.json').read_text())
        except (OSError,ValueError):time.sleep(5);continue
        if state.get('status')=='failed':raise SystemExit('CPU4 validation failed; keeping its recovery state')
        if state.get('status')=='complete':break
        time.sleep(5)
    report['status']='running';save()
    (ROOT/'state/distributed-4threads.json').write_text((ROOT/'state/distributed.json').read_text())
    (ROOT/'state/switch-cpu4-result.json').write_text((ROOT/'state/switch-result.json').read_text())
    run('linux-recovery',CONTROL+['restore','--context','500000'])
    run('linux-recovery-health',CONTROL+['health','--timeout','600'])
    props=get('/props');slots=get('/slots');models=get('/v1/models')
    (ROOT/'state/linux-recovery-props.json').write_text(json.dumps(props,ensure_ascii=False,indent=2)+'\n')
    answer=post('/v1/chat/completions',{'model':'nano-local','messages':[{'role':'user','content':'Reply with the word READY only.'}],'temperature':0,'reasoning_effort':'low','max_tokens':128})
    (ROOT/'logs/linux-recovery-generation.json').write_text(json.dumps(answer,ensure_ascii=False,indent=2)+'\n')
    report['linux_recovery']={'healthy':True,'slots_context':[x.get('n_ctx') for x in slots],
      'models':[x['id'] for x in models['data']],'generation_tokens':answer.get('usage',{}).get('completion_tokens'),
      'text':answer['choices'][0]['message'].get('content')};save()
    if not all(x.get('n_ctx',0)>=500000 for x in slots):raise RuntimeError('Linux recovery context did not match the original setting')
    run('stop-recovery',CONTROL+['stop'])
    cfg=json.loads((ROOT/'state/distributed-4threads.json').read_text())
    cfg.update({'context':65536,'rpc_threads':4,'rpc_debug_level':0,'verbose':False,'capture_compute':-1})
    cfg['extra_args']=[x for x in cfg.get('extra_args',[]) if x!='--no-warmup']
    configs=ROOT/'configs';configs.mkdir(exist_ok=True)
    for threads in [4,8]:
        preset=dict(cfg);preset['rpc_threads']=threads
        (configs/('mac-host-cpu%d.json'%threads)).write_text(json.dumps(preset,indent=2)+'\n')
    (ROOT/'state/distributed.json').write_text(json.dumps(cfg,indent=2)+'\n')
    run('nano-codex-config',[sys.executable,str(ROOT/'scripts/configure-codex.py'),'--context','65536'])
    run('operational-one-command',['/bin/bash',str(ROOT.parent/'start-nano.sh')])
    props=get('/props');slots=get('/slots');models=get('/v1/models')
    (ROOT/'state/operational-props.json').write_text(json.dumps(props,ensure_ascii=False,indent=2)+'\n')
    report['operational']={'slots_context':[x.get('n_ctx') for x in slots],'models':[x['id'] for x in models['data']],
      'config':cfg,'dedicated_codex_home':str(ROOT/'codex-home')};save()
    if [x['id'] for x in models['data']]!=['nano-local'] or not all(x.get('n_ctx')==65536 for x in slots):raise RuntimeError('Operational model/context mismatch')
    run('operational-generation',[sys.executable,str(ROOT/'scripts/measure-condition.py'),'operational','--runs','1'])
    run('operational-codex',[sys.executable,str(ROOT/'scripts/test-codex.py'),'operational','--runs','1'])
    folder=sorted((ROOT/'logs').glob('codex-edit-operational-*'))[-1]
    tests=json.loads((folder/'summary.json').read_text())
    if not tests or not all(x['success'] for x in tests):raise RuntimeError('Operational Codex edit/test failed')
    report['operational']['codex_tests']=tests
    import base64
    image=base64.b64encode((ROOT/'state/vision-test.png').read_bytes()).decode()
    result=post('/v1/chat/completions',{'model':'nano-local','messages':[{'role':'user','content':[{'type':'text','text':'Describe the shapes and colors from left to right in one short sentence.'},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+image}}]}],'max_tokens':128,'temperature':0,'reasoning_effort':'low'})
    (ROOT/'logs/vision-operational.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    text=result['choices'][0]['message'].get('content','');lower=text.lower()
    if not ('red' in lower and 'blue' in lower and any(x in lower for x in ['circle','disc','disk']) and any(x in lower for x in ['square','rectangle'])):raise RuntimeError('Operational image input failed')
    report['operational']['vision_text']=text
    report['operational']['swap']=subprocess.run(['sysctl','vm.swapusage'],capture_output=True,text=True).stdout.strip()
    report.update({'status':'complete','finished_at':datetime.datetime.now().astimezone().isoformat()});save()
    print('OPERATIONAL_MAC_NANO_READY',flush=True)
except SystemExit:
    raise
except BaseException as error:
    report.update({'status':'failed','error':str(error)});save()
    print('FINALIZATION_FAILED',error,flush=True)
    restored=subprocess.run(CONTROL+['restore','--context','500000']).returncode==0
    report['recovery_started']=restored;save()
    if restored:report['recovery_healthy']=subprocess.run(CONTROL+['health','--timeout','600']).returncode==0;save()
    sys.exit(1)
