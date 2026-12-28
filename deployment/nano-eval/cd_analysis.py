"""Analyze CUPTI activity windows offline. All interval math uses integer nanoseconds."""
from collections import defaultdict
from pathlib import Path
from bisect import bisect_left
import json
import re
import statistics as st
import sys


def union(rows):
    out=[]
    for a,b in sorted(rows):
        if a>=b:
            continue
        if not out or a>out[-1][1]:
            out.append((a,b))
        else:
            out[-1]=(out[-1][0],max(out[-1][1],b))
    return out


def length(rows):
    return sum(b-a for a,b in union(rows))


def overlap(x,y):
    return length(x)+length(y)-length(x+y)


def read(path):
    fields=[s.split() for s in path.read_text().splitlines()]
    cpu=[]
    gpu=[]
    for x in fields:
        if x[0]!='S':
            continue
        text=' '.join(x[4:])
        m=re.search(r'MUL_MAT_ID:ffn_moe_up-(\d+)',text)
        if m:
            row=(int(x[1]),int(x[2]),int(m[1]),'attn_norm-'+m[1]+' ' in text)
            if x[3]=='CPU':
                cpu.append(row)
            elif text.startswith("GET_ROWS:ffn_moe_slots-"):
                gpu.append(row)
    events=sorted((int(x[1]),int(x[2]),x[0],x[5:]) for x in fields if x[0] in ('M','K','Z') and 0<int(x[1])<int(x[2]))
    kernels=[(a,b,z[0]) for a,b,t,z in events if t=='K']
    copies=[(a,b,int(z[1])) for a,b,t,z in events if t=='M' and z[0]=='1' and int(z[1])>=1671168]
    return cpu,gpu,events,kernels,copies


def timeline(root,v,sparse=False):
    cpu,gpu,events,k,copies=read(root/(('sparse' if sparse else 'trace')+v))
    fid=[list(map(int,s.split()[1:])) for s in (root/(('sparsehost' if sparse else 'host')+v)).read_text().splitlines() if s.startswith('FID ')]
    n=len(gpu)
    assert n==448 and len(cpu)>=n
    if sparse:
        fid=fid[9*8*28:9*8*28+n]
    assert len(fid)==n
    def find(name):
        return [i for i,x in enumerate(k) if name in x[2]]
    joins=find('moe_weighted_reduction')
    route=find('topk_moe_cuda')
    mm=find('mm_ids_helper')
    assert len(mm)==2*n and len(joins)>=n and len(route)>=n
    t0=k[0][0]
    rows=[]
    ts=[x[0] for x in events]
    copy_ts=[x[0] for x in copies]
    for i in range(n):
        a,b,il,_=cpu[i]
        sub,end,l,early=gpu[i]
        assert il==l and early==(v=='D')
        j=joins[i]
        r=route[i]
        m=mm[2*i]
        e=mm[2*i+1]+2
        assert r<m<e==j-2 and k[r][0]<a<b<k[j][0]
        prev=joins[i-1]+1 if i else 0
        left=k[prev-1][1] if prev else t0
        right=k[j][1]
        assert 0<left<a and sub<=end<=a and right-left<1_000_000_000
        win=events[bisect_left(ts,left):bisect_left(ts,right)]
        active=[(s,min(t,right)) for s,t,_,_ in win]
        kernels=[(s,t) for s,t,kind,_ in win if kind=='K']
        dma=copies[bisect_left(copy_ts,left):bisect_left(copy_ts,right)]
        tokens,h,weighted,c,p,f,ev,size,req,ns,*hist=fid[i]
        assert sum(x[2] for x in dma)==size
        weights=[(s,t) for s,t,_ in dma]
        expert=[x[:2] for x in k[m:e+1]]
        # Identify the current layer's core, excluding any preceding dense layer.
        att=max(q for q in range(prev,m) if 'flash_attn_ext' in k[q][2] or 'gated_delta_net' in k[q][2])
        gdp='gated_delta_net' in k[att][2]
        assert (att>r)==early
        core=[k[att][:2]]
        if 'flash_attn_stream' in k[att+1][2]:
            core.append(k[att+1][:2])
        if early:
            sh=m-8
        else:
            sh=next(q for q in range(j+1,len(k)) if 'softcap' in k[q][2])-3
        assert 'softcap' in k[sh+3][2] and 'quantize' in k[sh][2]
        shared=[x[:2] for x in k[sh:sh+8]]
        router=[x[:2] for x in k[r-2:r+1]]
        idx=[x[:2] for x in k[prev:m] if 'lightning_indexer' in x[2]] if not gdp else []
        top=[x[:2] for x in k[prev:m] if 'top_k_' in x[2]] if not gdp else []
        assert bool(idx)==bool(top)==(sparse and not gdp)
        branch=[(a,b)]
        gpu_end=k[e][1]
        groups=dict(indexer=length(idx),topk_mask=length(top),cpu_indexer=overlap(branch,idx),
                    cpu_topk_mask=overlap(branch,top),dma_indexer_topk=overlap(weights,idx+top),
                    cpu=b-a,gpu_expert=length(expert),gpu_submit=end-sub,shared=length(shared),
                    router=length(router),core=length(core),dma=length(weights),decision=ns,
                    cpu_core=overlap(branch,core),dma_core=overlap(weights,core),
                    cpu_shared=overlap(branch,shared),cpu_expert=overlap(branch,expert),
                    cpu_gpu=overlap(branch,kernels),cpu_device=overlap(branch,active),
                    wait_cpu=max(0,b-gpu_end),wait_gpu=max(0,gpu_end-b),
                    idle=right-left-length(active),gpu_active=length(active),kernel=length(kernels),
                    other_kernel=length(kernels)-overlap(kernels,core+expert+router+shared+idx+top),
                    neither=right-left-length(active+branch),window=right-left,
                    join_gap=k[j][0]-max(b,gpu_end))
        assert min(groups.values())>=0
        def bounds(xs):
            return [round((t-t0)/1000,3) for t in (xs[0][0],xs[-1][1])] if xs else None
        positions=dict(indexer=bounds(idx),topk=bounds(top),cpu=bounds(branch),gpu=bounds(expert),core=bounds(core),shared=bounds(shared),
                       dma=bounds(weights),router=bounds(router),submit=bounds([(sub,end)]))
        rows.append(dict(layer=il,ubatch=i//28,tokens=tokens,core_type='GDP' if gdp else 'MQA',
                         fills=f,cpu=c,pairs=p,hits=h,weighted_hits=weighted,us={k:x/1000 for k,x in groups.items()},
                         bounds_us=positions))
    return rows


def total(rows):
    d={key:round(sum(r['us'][key] for r in rows)/1000,6) for key in rows[0]['us']}
    d.update(gpu_hidden=d['cpu_gpu']/d['kernel'],cpu_hidden=d['cpu_gpu']/d['cpu'],
             shared_hidden=d['cpu_shared']/d['shared'],core_hidden=d['cpu_core']/d['core'])
    return d


def model(rows):
    # Freeze the observed hit set. Transfer is charged before both branches.
    p=sum(x['us']['dma'] for x in rows)/sum(x['fills'] for x in rows)
    def scenario(move,serial,cpu_scale):
        total_us=0
        moved=0
        for row in rows:
            u=row['us']
            count=round(row['cpu']*move) if move>=0 else -row['fills']
            moved+=count
            # Average random CPU miss; reverse sensitivity uses n=6 for every GPU miss.
            work=count/row['cpu'] if count>0 else 6*count/max(1,row['pairs'])
            delta_cpu=-u['cpu']*work*cpu_scale
            delta_gpu=count*u['gpu_expert']/(row['hits']+row['fills'])
            delta_dma=p*count*serial
            gap=u['wait_cpu']-u['wait_gpu']
            total_us+=u['window']+delta_dma+max(delta_cpu,delta_gpu-gap)-max(0,-gap)
        return dict(moved=moved,ms=total_us/1000,tps=508e6/total_us)
    return dict(dma_us_per_fill=p,base=scenario(0,1,1),
                scenarios=[dict(move=m,serial=s,cpu_scale=c,**scenario(m,s,c))
                           for m in (-1,.1,.25,.5) for s,c in [(1,1),(.5,1),(0,1),(1,.75)]])


def tensor_check(root):
    def load(v):
        d=defaultdict(list)
        for line in (root/('check'+v)).read_text().splitlines():
            if len(line.split())!=6:
                continue
            key,width,n,h,sorted_hash,bad=line.split()
            if key.startswith("l_out-") and int(n)==3072:
                key="decode_"+key
            d[key].append((width,n,h,sorted_hash,int(bad)))
        return d
    a,b=load('C'),load('D')
    assert a.keys()==b.keys() and a
    result={}
    for key in sorted(a):
        assert len(a[key])==len(b[key]) and all(x[:2]==y[:2] for x,y in zip(a[key],b[key]))
        result[key]=dict(calls=len(a[key]),rows=sum(int(x[1]) for x in a[key]),
                         different=sum(x[2]!=y[2] for x,y in zip(a[key],b[key])),
                         sorted_different=sum(x[3]!=y[3] for x,y in zip(a[key],b[key])),
                         nonfinite=sum(x[4]+y[4] for x,y in zip(a[key],b[key])))
    return result


def summary(runs):
    def flatten(d,prefix=""):
        for key,x in d.items():
            if isinstance(x,dict):
                yield from flatten(x,prefix+key+".")
            elif isinstance(x,(float,int)):
                yield prefix+key,x
    groups=defaultdict(lambda:defaultdict(list))
    for row in runs:
        group=groups[row['kind']+str(row['n'])+row['variant']]
        for name,val in flatten(row):
            group[name].append(val)
    return {key:{name:[st.median(x),min(x),max(x)] for name,x in fields.items()} for key,fields in groups.items()}


def by_layer(rows):
    return {str(il):total([r for r in rows if r['layer']==il]) for il in sorted({r['layer'] for r in rows})}


def host_stats(path):
    data=[list(map(int,s.split("NANO_MOE_HOST ")[1].split())) for s in path.read_text().splitlines() if 'NANO_MOE_HOST ' in s]
    assert data
    return {str(il):dict(zip(('read_wait_us','plan_us','submit_us'),map(sum,list(zip(*(r for r in data if r[0]==il or il=='all')))[-3:])))
            for il in ['all']+sorted({r[0] for r in data})}


def report(root):
    files={p.stem:json.loads(p.read_text()) for p in sorted(root.glob("*.json")) if p.name!='SHORTCUT-CD.json'}
    speed=[x for k,x in files.items() if k.startswith("speed-")]
    assert len(speed)==16 and all(x['cached']==0 for x in speed)
    profile={}
    for name in ['trace','sparse']:
        profile[name]={}
        for v in 'CD':
            rows=timeline(root,v,name=='sparse')
            profile[name][v]=dict(total_ms=total(rows),layer_ms=by_layer(rows),rows=rows,
                by_type_ms={t:total([x for x in rows if x['core_type']==t]) for t in ['GDP','MQA']})
        x,y=[profile[name][v]['rows'] for v in 'CD']
        assert len(x)==len(y) and all((a['layer'],a['tokens'],a['ubatch'])==(b['layer'],b['tokens'],b['ubatch']) for a,b in zip(x,y))
        profile[name]['C_minus_D_ms']=(total(x)['window']-total(y)['window'])
    return dict(source="1db88fd091a8d80d79cb948aae04da82e9fd6cb9",runtime="profiles/F",
        environment=json.loads(Path(__file__).with_name('FIDDLER.json').read_text())['environment'],
        delta={"C":{},"D":{"NANO_PREFILL_SHORTCUT":"1"}},shortcut="shared",threshold=6,
        block_C=["attention","router","plan","fill","gpu_expert || cpu_expert","merge","shared","output"],
        block_D=["router","plan","fill","(attention, shared, gpu_expert) || cpu_expert","merge","output"],
        summary_order=["median","min","max"],speed=summary(speed),runs=files,
        tensor_check=tensor_check(root),profile=profile,host_us={v:{'2048':host_stats(root/('plan'+v)),
                 '8192':host_stats(root/('sparsehost'+v))} for v in 'CD'},
        formula="T'=T+serial*P*delta_fills+max(delta_CPU,delta_GPU-gap)-max(0,-gap), gap=CPU_end-GPU_end",
        units=dict(bounds_us="relative to first valid kernel, first start and last end",us="us",total_ms="ms, hidden ratios unitless",
                   layer_ms="ms, hidden ratios unitless",speed="tokens/s, seconds, MiB, percent; see Markdown"),
        capture=dict(trace="508 host tokens of 512",sparse="512 tokens at offset 2304",excluded_zero_timestamps={v:sum(line.startswith("K 0 0 ") for line in (root/("sparse"+v)).read_text().splitlines()) for v in "CD"}),
        estimate_508=model(profile['trace']['D']['rows']),target_s=8192/250,
        reproduce="python3 deployment/nano-eval/shortcut_cd.py NEW_PRIVATE_DIRECTORY")



if __name__=="__main__":
    root=Path(sys.argv[1])
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    result=report(root)
    (root/"SHORTCUT-CD.json").write_text(json.dumps(result,allow_nan=False,separators=(",",":")).replace('},{"layer":','},\n{"layer":')+"\n")
