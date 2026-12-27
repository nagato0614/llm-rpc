"""Checkpoints are immutable and keyed by inputs, independently of run identity."""
from pathlib import Path
import tempfile
import time

import data
import evaluate
import lab


class Store:
    def __init__(self, root, run_id, force=False):
        self.root = root
        self.run_id = run_id
        self.force = force
        root.mkdir(parents=True,exist_ok=True)

    def key(self,name,inputs):
        return data.digest([name,inputs])

    def inspect(self,name,inputs):
        key = self.key(name,inputs)
        path = self.root/key
        if self.force:
            return "new","force",None
        if not path.exists():
            return "new","missing or changed inputs",None
        try:
            record = lab.load(path/"checkpoint.json")
            data.require(record["key"]==key and record["complete"] and record["digest"]==data.digest(record["value"]),"checkpoint")
            files = {str(p.relative_to(path)):data.file_hash(p) for p in path.rglob("*")
                     if p.is_file() and p.name!="checkpoint.json"}
            data.require(files==record["files"],"artifact mismatch")
            return "reuse","validated",record
        except (OSError,ValueError,KeyError,TypeError):
            return "rerun","invalid checkpoint",None

    def get(self,name,inputs,callback):
        key = self.key(name,inputs)
        path = self.root/key
        action,reason,record = self.inspect(name,inputs)
        if record is None:
            folder = Path(tempfile.mkdtemp(dir=self.root,prefix="partial-"))
            start = time.time()
            value = callback(folder)
            files = {str(p.relative_to(folder)):data.file_hash(p) for p in folder.rglob("*") if p.is_file()}
            record = dict(key=key,complete=True,value=value,digest=data.digest(value),origin=self.run_id,
                          files=files,acquired=start,finished=time.time(),inputs=inputs)
            evaluate.replace(folder/"checkpoint.json",record)
            if path.exists():
                path.rename(Path(tempfile.mkdtemp(dir=self.root,prefix="old-"))/key)
            folder.rename(path)
        info = {k:record[k] for k in ("key","origin","acquired","finished","files")}
        info.update(action=action,reason=reason)
        return record["value"],info,path
