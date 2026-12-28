"""Keep POSIX-only runtime files local and put measurements on the configured SSD."""
import json
from pathlib import Path
import subprocess
import shutil
import tempfile

import data

STATE = Path.home()/".local/state"
ROOT = STATE/"nano-full"
CONFIG = ROOT/"ssd.json"
DATA_DIRS = ("runs","objects","formal/prefill100/capture","formal/prefill100/inputs",
             "formal/prefill100/results","formal/prefill100/runs","formal/prefill100/slots",
             "formal/development/slots")


def volume():
    if not CONFIG.is_file():
        return None
    spec = json.loads(CONFIG.read_text())
    path = Path(spec["mount"])
    result = subprocess.check_output(["findmnt","-n","-M",str(path),"-o","UUID,OPTIONS"],text=True,timeout=15)
    uuid, options = result.strip().split(maxsplit=1)
    data.require(uuid==spec["uuid"] and "rw" in options.split(","),"wrong SSD or read-only mount")
    return path


def validate():
    mount = volume()
    if mount is None:
        return
    data.require(not (ROOT/"migration-in-progress").exists(),"SSD migration not complete")
    for name in DATA_DIRS:
        path = ROOT/name
        data.require(path.is_symlink() and path.is_dir() and path.resolve()==mount/"nano-full"/name,
                     "missing report or data directory "+name)


def runtime_dir():
    root = ROOT/"runtime"
    root.mkdir(mode=0o700,exist_ok=True)
    return Path(tempfile.mkdtemp(dir=root,prefix="trial-"))


def collect_agent(folder,callback):
    """The Codex home needs Linux permissions and symlinks. Export only evaluation files."""
    if volume() is None:
        return callback(folder)
    work = runtime_dir()
    try:
        return callback(work)
    finally:
        for path in work.iterdir():
            if path.name in ("home","control","canary"):
                continue
            if path.is_dir():
                shutil.copytree(path,folder/path.name)
            elif path.is_file():
                shutil.copyfile(path,folder/path.name)


def prepare_force(run_id):
    root = ROOT/"force"/run_id
    target = volume()/"nano-full/force"/run_id
    for name in DATA_DIRS:
        if not name.startswith("formal/"):
            continue
        local = root/name
        remote = target/name
        local.parent.mkdir(parents=True,exist_ok=True)
        remote.mkdir(parents=True,exist_ok=True)
        local.symlink_to(remote,target_is_directory=True)
    return root/"formal"


def route_evaluation(root,acceptance):
    mount = volume()
    if mount is None:
        return
    base = STATE/"nano-acceptance" if acceptance else STATE/"nano-eval"
    if root.is_relative_to(ROOT):
        validate()
        if not root.is_relative_to(ROOT/"standalone"):
            return
        base = ROOT/"standalone"
    if not root.is_relative_to(base):
        return
    destination = mount/root.relative_to(STATE)
    for name in ("capture","slots","inputs","results","runs"):
        local, remote = root/name, destination/name
        if not local.is_symlink():
            data.require(not local.exists(),"existing evaluation directory requires migration: "+str(local))
            remote.mkdir(parents=True,exist_ok=True)
            local.symlink_to(remote,target_is_directory=True)
        data.require(local.resolve()==remote.resolve() and local.is_dir(),"wrong storage target: "+str(local))
