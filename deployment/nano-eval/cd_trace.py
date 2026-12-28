"""Separate activity and tensor diagnostics for the local screen."""
import subprocess
import shutil
from fiddler_build import HERE, SRC
from data import require


def setup(cfg,root,mode):
    sparse=mode=="sparse"
    if sparse:
        mode="trace"
        cfg["features"]["CD_SPARSE"]="1"
        cfg["features"]["NANO_BALANCE_TIMING"]="1"
        cfg["args"]+=["-lv","4"]
    sampler=(root/"sampler.inc").read_text()
    (root/"timed.inc").write_text(sampler.replace("    records.push_back(token);","    finish_trace(); records.push_back(token);"))
    so=root/(mode+".so")
    subprocess.run(["g++","-std=c++17","-shared","-fPIC","-O2","-I"+str(root),"-I"+str(HERE),
                    "-I"+str(SRC/"include"),"-I"+str(SRC/"ggml/include"),"-I/usr/local/cuda/include",
                    HERE/("cd_"+mode+".cpp"),"-ldl","-o",so]+
                   (["-L/usr/local/cuda/lib64","-Wl,-rpath,/usr/local/cuda/lib64","-lcupti"] if mode=="trace" else []),check=True)
    cfg["hook"]=str(so)
    if mode=="trace":
        cfg["features"].update(NANO_FID_PROFILE="1",NANO_MOE_HOST_PROFILE="1")


def collect(root,control,v,mode,log,offset):
    file=control/("trace" if mode=="sparse" else mode)
    require(0<file.stat().st_size<64*2**20,"capture")
    if mode in ("trace","sparse"):
        text=file.read_text()
        expected=448 if mode=="sparse" else 476
        require(text.count("moe_weighted_reduction")==expected and text.count("mm_ids_helper")==896,"incomplete CUDA trace")
    shutil.move(file,root/(mode+v))
    if mode in ("trace","sparse"):
        (root/(("host" if mode=="trace" else "sparsehost")+v)).write_text("\n".join(x for x in log.read_bytes()[offset:].decode(errors="replace").splitlines()
                                               if "NANO_MOE_HOST " in x or x.startswith("FID ")))
