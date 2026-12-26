#!/usr/bin/env python3
"""Read-only GPU/CPU/memory/network samples; requires no sudo."""
import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import plistlib
import re
import subprocess
import time

RPC_LOG=Path('/home/toru/project/llm/nano-mac-rpc/logs/rpc.log')
RPC_OFFSET=None

def run(args):
    return subprocess.run(args,capture_output=True,text=True,timeout=10).stdout

def linux_sample():
    global RPC_OFFSET
    stats={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key,value=line.split(':',1)
        if key in ['MemTotal','MemAvailable','SwapTotal','SwapFree']:stats[key+'_bytes']=int(value.split()[0])*1024
    stats['cpu_ticks']=[int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]]
    stats['clock_ticks_per_second']=os.sysconf('SC_CLK_TCK')
    stats['cpu_count']=os.cpu_count()
    stats['processes']=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            name=(proc/'comm').read_text().strip()
            if name not in ['llama-server','ggml-rpc-server']:continue
            s=(proc/'stat').read_text().rsplit(')',1)[1].split()
            stats['processes'].append({'pid':int(proc.name),'name':name,'cpu_ticks':int(s[11])+int(s[12]),'rss_bytes':int(s[21])*os.sysconf('SC_PAGE_SIZE')})
        except (OSError,ValueError,IndexError):pass
    stats['network']={}
    for line in Path('/proc/net/dev').read_text().splitlines()[2:]:
        name,values=line.split(':');v=values.split()
        stats['network'][name.strip()]={'rx_bytes':int(v[0]),'tx_bytes':int(v[8])}
    output=run(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free,power.draw','--format=csv,noheader,nounits']).strip()
    stats['cuda']=output
    if RPC_LOG.exists():
        size=RPC_LOG.stat().st_size
        if RPC_OFFSET is None or RPC_OFFSET>size:RPC_OFFSET=size
        start=RPC_OFFSET
        with RPC_LOG.open('rb') as stream:
            stream.seek(start);new=stream.read(16*1024*1024);RPC_OFFSET=stream.tell()
        trace=new.decode('utf8',errors='replace')
        counts={}
        for kind,device in re.findall(r'\[(graph_compute|graph_recompute)\] device: (\d+)',trace):
            key=kind+':device'+device;counts[key]=counts.get(key,0)+1
        stats['rpc_log_window']={'start_offset':start,'end_offset':RPC_OFFSET,'sample_epoch':time.time(),'executions':counts}
    return stats

def mac_sample():
    raw=subprocess.run(['ioreg','-r','-c','AGXAccelerator','-a','-l'],capture_output=True,timeout=10).stdout
    registry=plistlib.loads(raw)
    stats={'metal_processes':[]}
    def walk(x):
        if isinstance(x,dict):
            if 'PerformanceStatistics' in x:
                s=x['PerformanceStatistics']
                stats['metal']={k:v for k,v in s.items() if k in ['Device Utilization %','Renderer Utilization %','Tiler Utilization %','In use system memory']}
            if 'AppUsage' in x and 'IOUserClientCreator' in x:
                m=re.search(r'pid (\d+), (.*)',x['IOUserClientCreator'])
                if m and 'llama' in m.group(2):stats['metal_processes'].append({'pid':int(m.group(1)),'creator':m.group(2),'usage':x['AppUsage']})
            for value in x.values():walk(value)
        elif isinstance(x,list):
            for value in x:walk(value)
    walk(registry)
    stats['vm_stat']=run(['vm_stat'])
    stats['swap']=run(['sysctl','vm.swapusage']).strip()
    stats['network']=run(['netstat','-ibn','-I','en0'])
    stats['cpu_processes']=run(['ps','-A','-o','pid=,pcpu=,rss=,comm='])
    stats['cpu_processes']='\n'.join(x for x in stats['cpu_processes'].splitlines() if 'llama-server' in x)
    return stats

parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=int,default=3600)
parser.add_argument('--output');args=parser.parse_args()
deadline=time.monotonic()+args.seconds
out=open(args.output,'a',buffering=1) if args.output else None
while time.monotonic()<deadline:
    started=time.monotonic()
    sample={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'epoch':time.time(),'platform':platform.system()}
    try:sample.update(mac_sample() if platform.system()=='Darwin' else linux_sample())
    except Exception as e:sample['error']=str(e)
    encoded=json.dumps(sample,separators=(',',':'))+'\n'
    if out:out.write(encoded)
    else:print(encoded,end='',flush=True)
    time.sleep(max(0,1-(time.monotonic()-started)))
