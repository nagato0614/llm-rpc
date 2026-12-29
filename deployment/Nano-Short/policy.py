"""Only initial reference construction can consume the extended window."""

import contextlib, json, signal, time
from pathlib import Path

INITIAL = 10800
REGRESSION = 1800


def read(p):
    return json.loads(p.read_text())


def limit(folder):
    meta = folder / "meta.json"
    return read(meta).get("limit", INITIAL) if meta.exists() else INITIAL


class Reserved(Exception):
    pass


@contextlib.contextmanager
def reserve(folder, half, name):
    # Protect both remaining half-blocks of each other configuration.
    remaining = signal.getitimer(signal.ITIMER_REAL)[0]
    keep = 0
    if limit(folder) == INITIAL:
        order = ["plain", "stable", "l2-original"]
        other = order[order.index(name) + 1 :] if half == 0 and name in order else []
        keep = sum(
            1800
            for a in other
            for h in (0, 1)
            if not (folder / f"{h}-{a}" / "complete.json").exists()
        )
        if (
            half == 1
            and name not in ("stable", "plain")
            and not (folder / "1-stable" / "complete.json").exists()
        ):
            keep = 1800
    if not keep:
        yield
        return
    if remaining <= keep:
        raise Reserved()

    def stop(*_):
        raise Reserved()

    old = signal.signal(signal.SIGALRM, stop)
    start = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, remaining - keep)
    try:
        yield
    finally:
        signal.signal(signal.SIGALRM, old)
        signal.setitimer(
            signal.ITIMER_REAL, max(0.001, remaining - (time.monotonic() - start))
        )
