"""One-time offline migration. Verify before replacing any directory with a link."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil

import data
import evaluate
import storage

ROOT = storage.ROOT


def digest_files(directory):
    files = {}
    for path in directory.rglob("*"):
        data.require(not path.is_symlink(),"unexpected symlink: "+str(path))
        if path.is_file():
            files[str(path.relative_to(directory))] = data.file_hash(path)
    return files


def verify_capture(source,dest):
    manifests = sorted(source.glob("*/hashes.json"))
    data.require(manifests,"no captures")
    result = {}
    for manifest in manifests:
        prefix = manifest.parent.name
        expected = json.loads(manifest.read_text())
        for name in expected:
            data.require(Path(name).name==name,"invalid capture filename")
        expected["hashes.json"] = data.file_hash(manifest)
        expected["capture.log"] = data.file_hash(manifest.parent/"capture.log")
        result.update({prefix+"/"+name:value for name,value in expected.items()})
        data.require({p.name for p in manifest.parent.iterdir()}==set(expected),"capture list")
    data.require(digest_files(dest)==result,"capture hashes disagree")
    return result


def separate_runtime(root):
    for name,pattern in (("runs","*/probe"),("objects","partial-*/home")):
        for folder in (root/name).glob(pattern):
            dest = root/"runtime"/"pre-migration"/folder.relative_to(root)
            dest.parent.mkdir(parents=True,exist_ok=True)
            data.require(not dest.exists(),"existing runtime backup")
            folder.rename(dest)


def transfer(name,source,dest):
    if source.is_symlink():
        data.require(source.resolve()==dest.resolve(),"unexpected target")
        return
    data.require(source.is_dir(),"source directory missing")
    if name.endswith("/capture") and source==ROOT/"formal/prefill100/capture":
        hashes = verify_capture(source,dest)
    else:
        if not dest.exists():
            shutil.copytree(source,dest)
        hashes = digest_files(source)
        data.require(hashes==digest_files(dest),"hashes disagree: "+name)
    data.require(storage.volume() is not None,"mount missing")
    journal = ROOT/"migration"
    journal.mkdir(exist_ok=True)
    evaluate.replace(journal/(name.replace("/","_")+".json"),dict(path=str(dest),files=hashes))
    backup = source.with_name(source.name+".before-ssd")
    data.require(not backup.exists(),"backup exists")
    source.rename(backup)
    try:
        source.symlink_to(dest,target_is_directory=True)
        data.require(source.resolve()==dest.resolve(),"link failed")
    except BaseException:
        if source.is_symlink():
            source.unlink()
        backup.rename(source)
        raise
    # Only the verified source of this transfer is removed.
    shutil.rmtree(backup)
    print(name,len(hashes),"verified",flush=True)


def migrate(mount,uuid,acceptance):
    with (ROOT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not storage.CONFIG.exists():
            evaluate.replace(storage.CONFIG,dict(mount=str(mount),uuid=uuid))
        data.require(storage.volume()==mount,"wrong target")
        flag = ROOT/"migration-in-progress"
        flag.touch()
        separate_runtime(ROOT)
        for name in storage.DATA_DIRS:
            transfer(name,ROOT/name,mount/"nano-full"/name)
        for folder in acceptance:
            data.require(folder.startswith("accept-") and Path(folder).name==folder,"acceptance folder")
            for name in ("capture","slots","inputs","results","runs","control"):
                local = storage.STATE/"nano-acceptance"/folder/name
                if local.exists():
                    key = "nano-acceptance/"+folder+"/"+name
                    transfer(key,local,mount/key)
        for name in ("history.json","history-report.json","latest.json","replay-input.json"):
            source = ROOT/name
            if source.is_file():
                dest = mount/"nano-full"/name
                shutil.copyfile(source,dest)
                data.require(data.file_hash(source)==data.file_hash(dest),"metadata copy")
        for name in ("formal/prefill100/status.json",):
            source = ROOT/name
            dest = mount/"nano-full"/name
            shutil.copyfile(source,dest)
            data.require(data.file_hash(source)==data.file_hash(dest),"status copy")
        flag.unlink()
        storage.validate()
        print("migration complete",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mount",type=Path)
    parser.add_argument("uuid")
    parser.add_argument("acceptance",nargs="*")
    args = parser.parse_args()
    migrate(args.mount,args.uuid,args.acceptance)
