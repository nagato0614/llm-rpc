"""Verified, parallel gzip archives for Nano evaluation data."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import fcntl
import os
import shutil
import subprocess
import tempfile

import data
import storage


def archive_path(folder):
    return folder.with_name(folder.name+".tar.gz")


def exists(folder):
    return folder.is_dir() or archive_path(folder).is_file()


def enabled(folder):
    mount = storage.volume()
    return mount is not None and folder.resolve().is_relative_to(mount)


def pack(folder, names=None):
    target = archive_path(folder)
    if target.exists():
        raise FileExistsError(target)
    source = folder.parent if names else folder
    members = names or ["."]
    if not names and any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in folder.rglob("*")):
        raise ValueError(f"unsupported archive entry in {folder}")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        partial = Path(tmp)/target.name
        compressor = "pigz -1 -p 12"
        subprocess.run(["tar","-I",compressor,"-cf",partial,"-C",source,"--",*members],check=True)
        subprocess.run(["tar","-I",compressor,"-df",partial,"-C",source],check=True)
        if target.exists():
            raise FileExistsError(target)
        with partial.open("rb") as stream:
            os.fsync(stream.fileno())
        partial.rename(target)
        directory = os.open(folder.parent,os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        if names:
            for name in names:
                (source/name).unlink()
        else:
            shutil.rmtree(folder)


@contextmanager
def unpack(folder):
    if folder.exists() and archive_path(folder).exists():
        raise ValueError(f"ambiguous archive: {folder}")
    if folder.exists():
        yield folder
        return
    with tempfile.TemporaryDirectory(prefix="nano-eval-") as tmp:
        subprocess.run(["tar","-I","pigz","-xf",archive_path(folder),"-C",tmp,
                        "--no-same-owner","--no-same-permissions"],check=True)
        yield Path(tmp)


@contextmanager
def working(folder):
    if archive_path(folder).exists():
        with unpack(folder) as path:
            yield path
    else:
        yield folder
        if enabled(folder):
            pack(folder)


def snapshot(folder, key):
    pack(folder/key,[key+".json",key+".bin"])


def report_hash(path):
    with unpack(path.parent) as folder:
        return data.file_hash(folder/path.name)


def migrate():
    with (storage.ROOT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        storage.validate()
        with ExitStack() as locks:
            for path in sorted(storage.STATE.glob("nano-*/**/evaluation.lock")):
                handle = locks.enter_context(path.open("a"))
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            migrate_volume()


def migrate_volume():
    mount = storage.volume()
    if mount is None:
        raise ValueError("missing SSD")
    for root in (mount/"nano-full",mount/"nano-acceptance"):
        if not root.exists():
            continue
        for kind, marker in (("capture","hashes.json"),("inputs","manifest.json"),
                             ("results","result.json"),("objects","checkpoint.json")):
            for folder in sorted(root.glob("**/"+kind+"/*")):
                if folder.is_dir() and (folder/marker).is_file():
                    print(folder,flush=True)
                    pack(folder)
        for path in sorted(root.glob("**/slots/*/*.bin")):
            if path.with_suffix(".json").is_file():
                snapshot(path.parent,path.stem)
        for pattern in ("**/objects/partial-*","**/results/attempt-*","**/runs/*"):
            for folder in sorted(root.glob(pattern)):
                if folder.is_dir() and not folder.is_symlink():
                    pack(folder)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--migrate"]:
        migrate()
    elif len(sys.argv)>=3 and sys.argv[1].endswith(".tar.gz"):
        archive = Path(sys.argv[1]).resolve()
        with unpack(archive.with_name(archive.name[:-7])) as path:
            subprocess.run(sys.argv[2:],cwd=path,check=True)
    else:
        sys.exit("usage: records.py --migrate | FILE.tar.gz COMMAND [ARGS...]")
