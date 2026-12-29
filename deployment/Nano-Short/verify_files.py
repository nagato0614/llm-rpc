"""Use SHA-256 again if any GGUF inode metadata differs from the last check."""

import json, subprocess
from pathlib import Path


def fingerprint(p, h):
    s = Path(p).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, h]


def verify(files):
    cache = Path("verified-local.json")
    old = json.loads(cache.read_text()) if cache.exists() else {}
    current = {}
    for p, h in files.items():
        stamp = fingerprint(p, h)
        if not p.endswith(".gguf") or old.get(p) != stamp:
            assert (
                subprocess.check_output(["sha256sum", p], text=True).split()[0] == h
            ), p
            assert stamp == fingerprint(p, h)
        current[p] = stamp
    cache.write_text(json.dumps(current))
    return current
