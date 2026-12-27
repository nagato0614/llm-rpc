"""Flash Attention diagnostics for the contiguous, single-head probe fixtures."""
import math
import struct
import sys
from pathlib import Path

from data import require, file_hash
from client import percentile


def read(path):
    with Path(path).open("rb") as f:
        header = f.read(68)
        scale, bias, cap = struct.unpack_from("=fff",header,4)
        require(bias==cap==0 and scale>0,"unsupported attention parameters")
        tensors = []
        for _ in range(10):
            if f.read(1)==b"\x01":
                tensors.append(tensor(f))
        out = tensor(f)
        require(len(tensors)==4 and not f.read(1),"unexpected attention layout")
    return header,scale,tensors,out


def tensor(f):
    meta = f.read(80)
    typ,*dims,size = struct.unpack("=i4x4q4QQ",meta)
    fmt = {0:"f",1:"e"}[typ]
    stride = struct.calcsize(fmt)
    for n,nb in zip(dims[:4],dims[4:]):
        require(n==1 or nb==stride,"noncontiguous tensor")
        stride *= n
    require(stride==size,"tensor length")
    return meta,struct.unpack("="+str(math.prod(dims[:4]))+fmt,f.read(size))


def values(path):
    raw = Path(path).read_bytes()
    return struct.unpack("="+str(len(raw)//4)+"f",raw)


def ulp(x):
    bits = struct.unpack("=I",struct.pack("=f",x))[0]
    return -(bits & 0x7fffffff) if bits>>31 else bits


def distribution(actual,reference):
    require(len(actual)==len(reference)>0,"shape")
    require(all(map(math.isfinite,actual)) and all(map(math.isfinite,reference)),"nonfinite attention")
    errors = [abs(a-b) for a,b in zip(actual,reference)]
    failed = [i for i,e in enumerate(errors) if e>1e-4*(1+abs(reference[i]))]
    n = len(errors)
    return dict(n=n,maximum=max(errors),max_index=errors.index(max(errors)),mae=math.fsum(errors)/n,
                rmse=math.sqrt(math.fsum(x*x for x in errors)/n),
                relative=max(e/max(abs(b),1e-6) for e,b in zip(errors,reference)),
                p50=percentile(errors,.5),p95=percentile(errors,.95),p99=percentile(errors,.99),
                max_ulp=max(abs(ulp(a)-ulp(b)) for a,b in zip(actual,reference)),
                failed=failed,fraction=len(failed)/n)


def half(x):
    return struct.unpack("=e",struct.pack("=e",x))[0]


def reference(path):
    _,scale,tensors,out = read(path)
    q,k,v,mask = [t[1] for t in tensors]
    d,n = struct.unpack_from("=qq",tensors[0][0],8)
    length = len(k)//d
    require(len(q)==n*d and len(v)==len(k) and len(mask)==length*n,"single head only")
    result,rounded,weighted,condition = [],[],[],[]
    for i in range(n):
        row = q[i*d:(i+1)*d]
        scores = [math.fsum(a*b for a,b in zip(row,k[j*d:(j+1)*d]))*scale+mask[i*length+j]
                  for j in range(length)]
        maximum = max(scores)
        weights = [math.exp(s-maximum) for s in scores]
        total = math.fsum(weights)
        fp16 = [half(w) for w in weights]
        for col in range(d):
            column = v[col::d]
            result.append(math.fsum(a*b for a,b in zip(weights,column))/total)
            rounded.append(math.fsum(a*b for a,b in zip(fp16,column))/total)
            weighted.append(half(math.fsum(a*b for a,b in zip(fp16,column)))/total)
            condition.append(math.fsum(abs(a*b) for a,b in zip(weights,column))/total)
    return result,rounded,weighted,condition


def model_reference(path):
    """Independent Q8_0 GQA reference, preserving the captured query strides."""
    with Path(path).open("rb") as f:
        _,scale,bias,cap = struct.unpack("=i3f",f.read(16))
        require(bias==cap==0,"unsupported bias")
        f.seek(68)
        tensors = []
        for _ in range(10):
            if f.read(1)==b"\x01":
                meta = struct.unpack("=i4x4q4QQ",f.read(80))
                tensors.append((meta,f.read(meta[-1])))
        require(len(tensors)==4,"unexpected sources")
        out,expected = tensor(f)
    (qmeta,q),(kmeta,k),(vmeta,v),(mmeta,mask) = tensors
    d,n,heads,seq = qmeta[1:5]
    length = kmeta[2]
    require(qmeta[0]==0 and kmeta[0]==vmeta[0]==8 and mmeta[0]==1 and seq==1 and kmeta[3]==vmeta[3]==1,
            "unsupported GQA")
    def dequantize(raw,meta):
        rows = []
        for j in range(length):
            row = []
            for block in range(d//32):
                factor,*integers = struct.unpack_from("=e32b",raw,j*meta[6]+block*34)
                row.extend(factor*x for x in integers)
            rows.append(row)
        return rows
    keys = dequantize(k,kmeta)
    values = list(zip(*dequantize(v,vmeta)))
    result = []
    for row in range(n):
        m = struct.unpack_from("="+str(length)+"e",mask,row*mmeta[6])
        for h in range(heads):
            query = struct.unpack_from("="+str(d)+"f",q,row*qmeta[6]+h*qmeta[7])
            scores = [math.fsum(a*b for a,b in zip(query,key))*scale+offset for key,offset in zip(keys,m)]
            maximum = max(scores)
            weights = [math.exp(score-maximum) for score in scores]
            total = math.fsum(weights)
            result.extend(math.fsum(a*b for a,b in zip(weights,col))/total for col in values)
    return result,expected


def sweep_inputs(source,folder):
    """Vary one axis at a time, retaining the original stimulus as a separate case."""
    header,_,_,_ = read(source)
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    def save(name,n,d,length,seed,causal):
        def write(f,typ,width,rows,data):
            stride = 4 if typ==0 else 2
            size = width*rows*stride
            f.write(struct.pack("=i4x4q4QQ",typ,width,rows,1,1,stride,width*stride,size,size,size))
            f.write(struct.pack("="+str(width*rows)+("f" if typ==0 else "e"),*data))
        with (folder/(name+".bin")).open("wb") as f:
            f.write(header)
            for i,(typ,width,rows) in enumerate(((0,d,n),(1,d,length),(1,d,length),(1,length,n))):
                f.write(bytes([1]))
                if i==3:
                    vals = [(-math.inf if causal and j>length-n+r else 0.0) for r in range(n) for j in range(length)]
                elif seed:
                    import random
                    rng = random.Random(seed+i)
                    vals = [rng.randrange(-15,16)/16 for _ in range(width*rows)]
                else:
                    vals = [(j%31-15)/16 for j in range(width*rows)]
                write(f,typ,width,rows,vals)
            f.write(bytes(6))
            write(f,0,d,n,[0.0]*(d*n))
    for n in (1,2,4,8,16,32,64,128):
        save(f"n{n}",n,128,256,0,False)
    for length in (128,512):
        save(f"kv{length}",16,128,length,0,False)
    for d in (64,256):
        save(f"d{d}",16,d,256,0,False)
    for seed in (11,23,47):
        save(f"seed{seed}",16,128,256,seed,False)
    save("causal",16,128,256,0,True)


def diagnostic(path,output):
    cpu = read(path)[3][1]
    gpu = values(output)
    ref,rounded,weighted,_ = reference(path)
    return dict(cpu=distribution(cpu,ref),gpu=distribution(gpu,ref),
                original=distribution(gpu,cpu),weight_rounding=distribution(rounded,ref),
                value_rounding=distribution(weighted,ref),gpu_vs_rounded=distribution(gpu,rounded),
                gpu_vs_weighted=distribution(gpu,weighted),input_sha256=file_hash(path),
                output_sha256=file_hash(output))


def stages(path,output,exe,details=False):
    import subprocess
    _,scale,tensors,_ = read(path)
    q,k,v,mask = [t[1] for t in tensors]
    require((len(q),len(k),len(v),len(mask),scale)==(2048,32768,32768,4096,.125),"diagnostic shape")
    raw = subprocess.run([exe],input=struct.pack("=71680f",*(q+k+v+mask)),stdout=subprocess.PIPE,check=True).stdout
    arrays = struct.unpack("=28672f32768e32768f",raw)
    steps = [arrays[i*4096:(i+1)*4096] for i in range(7)]
    fp64 = [[] for _ in steps]
    for i in range(16):
        row = q[i*128:(i+1)*128]
        for part in range(16):
            start = i*256+part*16
            dot = [math.fsum(a*b for a,b in zip(row,k[j*128:(j+1)*128])) for j in range(part*16,part*16+16)]
            scaled = [a*.125 for a in dot]
            score = [a+b for a,b in zip(scaled,mask[start:start+16])]
            maximum = max(score)
            exp = [math.exp(x-maximum-3*.6931) for x in score] if math.isfinite(maximum) else [0.0]*16
            for arr,vals in zip(fp64,(dot,scaled,score,[maximum]*16,exp,[x/sum(exp) if sum(exp) else 0.0 for x in exp],[half(x) for x in exp])):
                arr.extend(vals)
    for i in (2,3):
        for j,b in enumerate(fp64[i]):
            if b==-math.inf:
                require(steps[i][j]==b,"mask mismatch")
        steps[i] = [0.0 if x==-math.inf else x for x in steps[i]]
        fp64[i] = [0.0 if x==-math.inf else x for x in fp64[i]]
    outputs = {}
    result = {key:distribution(a,b) for key,a,b in zip(("qk","scale","mask","max","exp","normalized","weights"),steps,fp64)}
    for key,offset in (("fp16_accumulator",28672),("fp32_accumulator",61440)):
        mixed = []
        for i in range(16):
            maxima = [steps[3][i*256+p*16] if any(steps[4][i*256+p*16:i*256+p*16+16]) else -math.inf for p in range(16)]
            scales = [math.exp(m-max(maxima)) for m in maxima]
            total = math.fsum(scales[p]*sum(steps[4][i*256+p*16:i*256+p*16+16]) for p in range(16))
            for j in range(128):
                mixed.append(math.fsum(scales[p]*arrays[offset+p*2048+i*128+j] for p in range(16))/total)
        outputs[key] = mixed
        result[key] = distribution(mixed,values(output))
    return (result,outputs) if details else result


def compare_mixed(cpu,actual,upstream,reference64,condition,independent):
    """Require agreement with upstream and an independent reconstruction of the MMA path."""
    original = distribution(actual,cpu)
    high = distribution(actual,reference64)
    baseline = distribution(upstream,reference64)
    reconstruction = distribution(actual,independent)
    require(len(condition)==len(actual),"condition size")
    # FP16 weight conversion and accumulator store, plus FP32 reduction of four warp
    # partials and four Stream-K blocks. This is a screening envelope, not a proof
    # of the hardware rounding model. The exact upstream gate is mandatory.
    u = 2**-11
    gamma = 2*u/(1-2*u)
    bound = [gamma*value+64*2**-24*(1+value) for value in condition]
    outside = [i for i,(a,b,t) in enumerate(zip(actual,reference64,bound)) if abs(a-b)>t]
    return dict(original=original,fp64=high,upstream_fp64=baseline,independent=reconstruction,
                outside=outside,upstream_identical=actual==upstream,
                passed=not outside and actual==upstream and not reconstruction["failed"])


def verify(path,output,upstream,exe):
    cpu = read(path)[3][1]
    ref,_,_,condition = reference(path)
    measures,outputs = stages(path,output,exe,True)
    result = compare_mixed(cpu,values(output),values(upstream),ref,condition,outputs["fp16_accumulator"])
    result["stages"] = measures
    result["input_sha256"] = file_hash(path)
    result["output_sha256"] = file_hash(output)
    result["upstream_sha256"] = file_hash(upstream)
    require(not distribution(cpu,ref)["failed"],"CPU reference mismatch")
    require(not any(measures[k]["failed"] for k in ("qk","scale","mask","max","exp","normalized","weights")),"stage mismatch")
    return result


if __name__=="__main__":
    import json
    if sys.argv[1]=="model":
        ref,expected = model_reference(sys.argv[2])
        print(json.dumps(distribution(expected,ref),allow_nan=False))
        sys.exit(0)
    if sys.argv[1]=="sweep":
        sweep_inputs(*sys.argv[2:])
        sys.exit(0)
    operation = {2:diagnostic,3:stages,4:verify}[len(sys.argv)-1]
    print(json.dumps(operation(*sys.argv[1:]),allow_nan=False))
