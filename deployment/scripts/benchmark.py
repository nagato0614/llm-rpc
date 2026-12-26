#!/usr/bin/env python3
"""Identical chat requests, cold/cache-reuse pairs; records SSE timings and server token timings."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parent.parent

def post(path,payload):
    request=urllib.request.Request(URL+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    return urllib.request.urlopen(request,timeout=1200)

def request_one(prompt,reuse,max_tokens,out):
    payload={'model':'nano-local','messages':[{'role':'user','content':prompt}],
      'max_tokens':max_tokens,'temperature':0,'seed':42,'reasoning_effort':'low',
      'stream':True,'stream_options':{'include_usage':True},'cache_prompt':reuse,'id_slot':0,'timings_per_token':True}
    started=time.perf_counter();first=None;last=None;chunks=[];usage=None;timings=None
    finished=False
    with post('/v1/chat/completions',payload) as response:
        for raw in response:
            line=raw.decode('utf8').strip()
            if not line.startswith('data:'):continue
            data=line[5:].strip()
            if data=='[DONE]':
                finished=True
                break
            event=json.loads(data);chunks.append(event)
            now=time.perf_counter()
            for choice in event.get('choices',[]):
                delta=choice.get('delta',{})
                if delta.get('content') or delta.get('reasoning_content'):
                    if first is None:first=now
                    last=now
            if event.get('usage'):usage=event['usage']
            if event.get('timings'):timings=event['timings']
    ended=time.perf_counter()
    result={'request':payload,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'ttft_s':first-started if first is not None else None,'elapsed_s':ended-started,
      'generation_span_s':last-first if first is not None and last is not None else None,
      'usage':usage,'timings':timings,'events':chunks}
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    if not finished or first is None or not usage or not timings:
        raise ValueError('Incomplete SSE response in '+out.name)
    if usage.get('completion_tokens') != timings.get('predicted_n') or (not reuse and timings.get('cache_n') != 0):
        raise ValueError('Inconsistent token counts in '+out.name)
    return {k:v for k,v in result.items() if k not in ['events','request']}

parser=argparse.ArgumentParser();parser.add_argument('condition');parser.add_argument('--runs',type=int,default=3)
parser.add_argument('--max-tokens',type=int,default=128);parser.add_argument('--long',action='store_true')
parser.add_argument('--only-long',action='store_true')
parser.add_argument('--cold-only',action='store_true',help='Send only requests with cache_prompt=false.')
parser.add_argument('--port',type=int,default=18080,help='Loopback API port (default: 18080).')
args=parser.parse_args()
URL='http://127.0.0.1:%d'%args.port
folder=ROOT/'logs'/('benchmark-'+args.condition+'-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
folder.mkdir(parents=True)
summary=[]
cache_modes=[('cold',False)] if args.cold_only else [('cold',False),('reuse',True)]
prompts={'short':'Write a Python function that merges overlapping integer intervals. Explain the algorithm and give three edge cases. Do not use tools.'}
if args.only_long:prompts={}
if args.long or args.only_long:
    source='\n'.join('record %04d: sensor alpha=17 beta=23 gamma=41 delta=59; status normal.'%i for i in range(360))
    prompts['long']=source+'\nSummarize the records and write a Python function to validate their structure. Do not use tools.'
for kind,prompt in prompts.items():
    for run in range(args.runs):
        for label,reuse in cache_modes:
            print('REQUEST',args.condition,kind,run+1,label,flush=True)
            try:
                result=request_one(prompt,reuse,args.max_tokens,folder/('%s-%d-%s.json'%(kind,run+1,label)))
                row={'condition':args.condition,'kind':kind,'run':run+1,'cache':label,**result}
            except Exception as e:
                row={'condition':args.condition,'kind':kind,'run':run+1,'cache':label,'error':str(e)}
            summary.append(row)
            (folder/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
            print(json.dumps(row,ensure_ascii=False),flush=True)
print('RESULTS',folder,flush=True)
sys.exit(1 if any('error' in row for row in summary) else 0)
