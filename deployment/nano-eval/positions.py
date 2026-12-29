"""Observe completed requests without touching inference, model, slot or service state."""

import http.client
import json
import sys
import time
from pathlib import Path

from counts import counts

root = Path(__file__).resolve().parents[2]


def watch(tag):
    pid = json.loads((root / (tag + ".actual")).read_text())["pid"]

    def alive():
        return Path("/proc", str(pid)).exists() and (root / "server.log").exists()

    last = None
    with (
        (root / "server.log").open() as log,
        (root / (tag + ".positions")).open("a") as out,
    ):
        while alive():
            lines = log.readlines()
            if last is None or any(
                "draft acceptance =" in l or "stop processing:" in l for l in lines
            ):
                time.sleep(0.08)
                try:
                    m = counts(19371)
                    if m and last != m:
                        print(
                            json.dumps({"ts": time.time(), "pid": pid, "counters": m}),
                            file=out,
                            flush=True,
                        )
                        last = m
                except (
                    OSError,
                    http.client.HTTPException,
                    ValueError,
                    IndexError,
                ) as exc:
                    print(f"Metrics unavailable: {exc}", file=sys.stderr)
            time.sleep(0.2)


if __name__ == "__main__":
    watch(sys.argv[1])
