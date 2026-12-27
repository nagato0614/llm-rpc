"""Create a private configuration from explicit trial inputs, never from a live server."""
import argparse
import json
from pathlib import Path
from lab import file_hash
from data import write, require

def model(args, name):
    binary = getattr(args,name).resolve()
    libraries = binary.parent
    files = [args.model,args.hook,binary,args.probe,*libraries.glob("*.so*")]
    slots = args.out.parent/(name+"-slots")
    slots.mkdir(mode=0o700)
    settings = ["-m",str(args.model),"--alias","nano-local","-t","8","-tb","8","-b","256",
                "-ub",str(args.ubatch if name=="candidate" else 32),"-fa","on","-ctk","q8_0",
                "-ctv","q8_0","--load-mode","dio","--reasoning-effort","low","--predict","-1",
                "--cache-ram","0","--fit","off","-ngl","99","--cpu-moe","--no-repack",
                "--moe-cache-mib",str(args.cache if name=="candidate" else 5120),
                "--moe-cache-cpu-share","0.5","--metrics"]
    capture = args.capture.resolve()
    return dict(server=str(binary),model=str(args.model),model_sha256=args.sha,
                args=settings,hook=str(args.hook),libraries=str(libraries),slots=str(slots),
                vocab=args.vocab,artifacts={str(p):file_hash(p) for p in files},
                micro=str(args.probe),native_probe=True,capture=str(capture),
                capture_index_sha256=file_hash(capture/"index"),
                capture_files={p.name:file_hash(p) for p in capture.glob("*.bin")})

def main():
    p = argparse.ArgumentParser()
    for name in ("out","baseline","candidate","model","hook","probe","capture","data"):
        p.add_argument(name,type=lambda s:Path(s).resolve())
    p.add_argument("--vocab",type=int,required=True)
    p.add_argument("--ubatch",type=int,default=16)
    p.add_argument("--cache",type=int,default=6656)
    args = p.parse_args()
    require(not args.out.exists(),"output exists")
    args.sha = file_hash(args.model)
    require(json.loads((args.data/"manifest.json").read_text())["tokenizer"]==args.sha,"tokenizer")
    write(args.out,dict(baseline=model(args,"baseline"),candidate=model(args,"candidate"),
                        data=str(args.data),results=str(args.out.parent/"results"),calibration={}))

if __name__=="__main__":
    main()
