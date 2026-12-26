#!/usr/bin/env python3
"""Nano RPC trial lifecycle. All cross-host connections use a pinned SSH host key."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
REMOTE = "/home/toru/project/llm/nano-mac-rpc"
SSH = ["ssh", "-i", str(Path.home()/".ssh/id_ed25519_nano_linux"),
       "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ForwardAgent=no", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
HOST = "toru@192.168.1.13"

def remote(args, check=True):
    return subprocess.run(SSH+[HOST, shlex.join([str(x) for x in args])], check=check)

def stop_remote_units(*units):
    # Transient units are collected after stopping; absence is an ordinary state.
    script='for unit do if systemctl --user show "$unit" -p LoadState --value 2>/dev/null | grep -qx loaded; then systemctl --user stop "$unit" || exit; fi; done'
    remote(['sh','-c',script,'nano-stop',*units])

def occupied(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0

def launch(name, command, env=None):
    state=ROOT/"state"/(name+".json")
    if state.exists():
        old=json.loads(state.read_text())
        try:
            os.kill(old["pid"],0)
            raise RuntimeError(name+" is already running; inspect "+str(state))
        except ProcessLookupError:
            pass
    log=ROOT/"logs"/(name+"-"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")+".log")
    with log.open("ab", buffering=0) as out:
        proc=subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                              start_new_session=True, cwd=ROOT, env=env)
    state.write_text(json.dumps({"pid":proc.pid,"argv":command,"log":str(log)},indent=2)+"\n")
    print(name,"PID",proc.pid,"LOG",log,flush=True)
    return proc

def stop_local(name):
    state=ROOT/"state"/(name+".json")
    if not state.exists(): return
    d=json.loads(state.read_text());pid=d["pid"]
    r=subprocess.run(["ps","-p",str(pid),"-o","command="],capture_output=True,text=True)
    if r.returncode == 0:
        expected="llama-server" if name=="server" else "ssh"
        if expected not in r.stdout:
            raise RuntimeError("Refusing to stop reused PID "+str(pid))
        os.kill(pid,signal.SIGTERM)
        for _ in range(100):
            try: os.kill(pid,0)
            except ProcessLookupError: break
            time.sleep(.1)
        else:
            raise RuntimeError("Process did not stop: "+str(pid))
    state.unlink()

def tunnel(kind):
    port=50052 if kind=="rpc" else 18080
    destination=50052 if kind=="rpc" else 8080
    if occupied(port): raise RuntimeError("Local port is already in use: "+str(port))
    proc=launch("tunnel-"+kind,SSH+["-N","-o","ExitOnForwardFailure=yes","-L",
                "127.0.0.1:%d:127.0.0.1:%d"%(port,destination),HOST])
    for _ in range(100):
        if proc.poll() is not None: raise RuntimeError("SSH tunnel exited")
        if occupied(port): return
        time.sleep(.1)
    raise RuntimeError("SSH tunnel did not become ready")

def start_baseline(ctx):
    stop_local("server");stop_local("tunnel-rpc");stop_local("tunnel-api")
    stop_remote_units("nano-mac-rpc-rpc.service")
    remote(["systemd-run","--user","--unit=nano-mac-rpc-baseline","--collect","--service-type=exec",
            "--setenv=NANO_CTX="+str(ctx),
            "--property=StandardOutput=append:"+REMOTE+"/logs/baseline.log",
            "--property=StandardError=inherit","/bin/bash",REMOTE+"/linux-baseline.sh"])
    tunnel("api")

def check_baseline_idle():
    active=remote(["systemctl","--user","is-active","--quiet","nano-mac-rpc-baseline.service"],check=False)
    if active.returncode != 0:
        normal=remote(["systemctl","--user","is-active","--quiet","mistral-nano.service"],check=False)
        if normal.returncode == 0:
            raise RuntimeError("The original Linux Nano service is active; finish its tasks and stop it before the trial")
        return
    check = "import json,urllib.request; s=json.load(urllib.request.urlopen('http://127.0.0.1:8080/slots',timeout=3)); busy=any(x.get('is_processing',False) for x in s); print('BASELINE_BUSY' if busy else 'BASELINE_IDLE'); raise SystemExit(1 if busy else 0)"
    result=remote(["python3","-c",check],check=False)
    if result.returncode != 0:
        raise RuntimeError("Baseline is busy or cannot be inspected; it was not stopped")

def start_rpc():
    check_baseline_idle()
    stop_remote_units("nano-mac-rpc-baseline.service")
    stop_local("server");stop_local("tunnel-api")
    config_path=ROOT/"state/distributed.json"
    rpc_config=json.loads(config_path.read_text()) if config_path.exists() else {}
    rpc_debug=rpc_config.get("rpc_debug_level",2)
    rpc_threads=rpc_config.get("rpc_threads",8)
    rpc_binary=rpc_config.get("rpc_binary","build-cuda-rpc/bin/ggml-rpc-server")
    remote(["systemd-run","--user","--unit=nano-mac-rpc-rpc","--collect","--service-type=exec",
            "--setenv=GGML_RPC_DEBUG="+str(rpc_debug),
            "--setenv=XDG_CACHE_HOME="+REMOTE+"/cache/rpc-tensors",
            "--property=StandardOutput=append:"+REMOTE+"/logs/rpc.log",
            "--property=StandardError=inherit",REMOTE+"/"+rpc_binary,
            "--host","127.0.0.1","--port","50052","--device","CUDA0,CPU","--threads",str(rpc_threads),"--cache"])
    ready="import socket,time\nend=time.monotonic()+30\nwhile time.monotonic()<end:\n s=socket.socket(); r=s.connect_ex(('127.0.0.1',50052)); s.close()\n if r==0: print('RPC_READY'); break\n time.sleep(.2)\nelse: raise SystemExit('RPC listener did not become ready')\n"
    remote(["python3","-c",ready])
    tunnel("rpc")

def start_distributed(config):
    if not (ROOT/"state/models-verified.txt").exists():raise RuntimeError("Model SHA-256 verification is missing")
    cfg=json.loads(Path(config).read_text())
    cache_dir=Path(cfg.get("prompt_cache_dir",str(ROOT/"cache"/("distributed-prompts-"+str(cfg.get("context",8192))))))
    if occupied(18080):raise RuntimeError("Local port 18080 is already in use")
    command=[str(ROOT/cfg.get("mac_binary","build-metal-rpc/bin/llama-server")),"-m",str(ROOT/"models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"),
      "--mmproj",str(ROOT/"models/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"),"--no-mmproj-offload",
      "--host","127.0.0.1","--port","18080","--alias","nano-local","--rpc","127.0.0.1:50052",
      "--device",cfg["devices"],"--split-mode","layer","--tensor-split",cfg["tensor_split"],
      "--fit","off","-ngl","99","--no-repack","--moe-cache-mib",str(cfg.get("moe_cache_mib",0)),
      "--moe-cache-cpu-share",str(cfg.get("moe_cache_cpu_share",0)),
      "-c",str(cfg.get("context",8192)),"-np","1","-t","8","-tb","8","-b","256","-ub",str(cfg.get("ubatch",128)),
      "-fa","on","-ctk","q8_0","-ctv","q8_0","--load-mode","mmap","--reasoning-effort","low","--predict","32768",
      "--cache-ram","1024","--cache-disk",str(cache_dir),"--cache-disk-max-size","4096",
      "--metrics"]+(["--verbose"] if cfg.get("verbose",True) else [])+cfg.get("extra_args",[])
    cache_dir.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update({"METAL_CAPTURE_ENABLED":"1","GGML_METAL_CAPTURE_COMPUTE":str(cfg.get("capture_compute",50)),"GGML_RPC_DEBUG":str(cfg.get("client_rpc_debug_level",1))})
    env.update({str(k):str(v) for k,v in cfg.get("env",{}).items()})
    launch("server",command,env)

def stop_all():
    stop_local("server");stop_local("tunnel-api");stop_local("tunnel-rpc")
    stop_remote_units("nano-mac-rpc-rpc.service","nano-mac-rpc-baseline.service")

def health(timeout):
    until=time.monotonic()+timeout
    while True:
        try:
            with urllib.request.urlopen("http://127.0.0.1:18080/health",timeout=3) as response:
                d=json.load(response)
            if d.get("status")=="ok": print(json.dumps(d));return
        except Exception:pass
        if time.monotonic()>=until:raise RuntimeError("Nano health check timed out")
        time.sleep(2)

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("action",choices=["baseline-start","rpc-start","distributed-start","server-stop","stop","restore","health","tunnel-api","tunnel-rpc"])
parser.add_argument("--context",type=int,default=500000)
parser.add_argument("--config",default=str(ROOT/"state/distributed.json"))
parser.add_argument("--timeout",type=int,default=3)
args=parser.parse_args()
try:
    if args.action in ["baseline-start","restore"]:
        if args.action=="restore":stop_all()
        start_baseline(args.context)
    elif args.action=="rpc-start":start_rpc()
    elif args.action=="distributed-start":start_distributed(args.config)
    elif args.action=="server-stop":stop_local("server")
    elif args.action=="stop":stop_all()
    elif args.action=="health":health(args.timeout)
    elif args.action.startswith("tunnel-"):tunnel(args.action.split("-",1)[1])
except Exception as error:
    print("ERROR:",error,file=sys.stderr);sys.exit(1)
