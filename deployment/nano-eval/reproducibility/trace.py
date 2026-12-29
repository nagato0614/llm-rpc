"""Reduce stable observer logs and page hashes without exporting runtime logs."""

from analyze import D, W, json, sha

archive = json.loads((D / "S-route.json").read_text())
assert all(sha(D / path) == digest for path, digest in archive["files"].items())


def selections(lines):
    slots = {}
    blocks = []
    start = 0
    for line in lines:
        if not line.startswith("L2SLOT "):
            continue
        _, width, name, *pairs = line.split()
        width, layer = int(width), int(name.rsplit("-", 1)[1])
        assert len(pairs) == 10 * width
        if layer == 3:
            start = sum(blocks)
            blocks.append(width)
        for j, pair in enumerate(pairs):
            e, slot = map(int, pair.split(","))
            key = layer, start + j // 10, j % 10
            assert key not in slots
            slots[key] = (e, int(slot >= 1595), slot)
    assert len(slots) == sum(blocks) * 280
    return slots, blocks


ref, blocks = selections((D / (archive["session"] + ".log")).read_text().splitlines())
assert len(ref) == 70560 and blocks == [32] * 6 + [28, 32]


def routes(lines):
    actual, widths = selections(lines)
    assert actual.keys() == ref.keys()
    out = {
        "ubatches": widths,
        "selected": len(actual),
        "cpu": sum(x[1] for x in actual.values()),
        "cpu_ref": sum(x[1] for x in ref.values()),
    }
    for j, key in enumerate(("expert", "cpu_flag", "slot")):
        diff = [k for k, v in actual.items() if v[j] != ref[k][j]]
        first = diff[0] if diff else None
        out[key] = {
            "count": len(diff),
            "first": [first, ref[first], actual[first]] if first else None,
        }
    out["same_id_changed_cpu"] = sum(
        v[0] == ref[k][0] and v[1] != ref[k][1] for k, v in actual.items()
    )
    return out


def pages(name, n, step, length):
    suffix = f"-{n}-{step}.state"
    base = (
        D / f"S-fixed-{length}{suffix}"
        if step
        else next(D.glob("S-route-*" + suffix), None)
    )
    if not base or not base.exists():
        return None
    matches = list(W.glob(name + "-*" + suffix))
    if (W / (name + suffix)).exists():
        matches.append(W / (name + suffix))
    if not matches:
        return None
    x = max(matches, key=lambda path: path.stat().st_size).read_bytes()
    if len(x) < 100000:
        return None
    y = base.read_bytes()
    assert len(x) == len(y)
    kv = 24 + 12 * n + 16 * (12 + 272 * n)
    idx = 24 + 12 * n + 8 * (12 + 136 * n)
    size = kv + 65902112 + idx
    assert (size + 4095) // 4096 * 8 == len(x)
    out = {"equal": x == y}
    for label, left, right in (
        ("kv", 0, kv),
        ("recurrent", kv, size - idx),
        ("indexer", size - idx, size),
    ):
        span = range((left + 4095) // 4096, right // 4096)
        diff = [i for i in span if x[i * 8 : i * 8 + 8] != y[i * 8 : i * 8 + 8]]
        out[label] = [len(diff), len(span), diff[0] if diff else None]
    return out


def reduce_trial(row):
    name = row["summary"]["mode"]
    n = row["summary"]["n"]
    edges = row["edges"]
    boundaries = [
        list(map(int, s.split()[1:])) for s in edges if s.startswith("BATCH ")
    ]
    seen = []
    for s in edges:
        if s.startswith("L2EDGE "):
            values = list(map(int, s.split()[3:]))
            if values not in seen:
                seen.append(values)
    result = {
        "group": row["group"],
        "cache_n": row["cache_n"],
        "batches": boundaries,
        "edges": seen,
        "slots": row["slots"],
        "states": {},
    }
    if row["slots"] and n == 256:
        log = (W / (row["group"] + ".log")).read_text().splitlines()
        end = next(
            i
            for i, line in enumerate(log)
            if line.startswith("L2STATE ") and "/" + name + "-" in line
        )
        # For grouped requests locate the task boundary before this request.
        begin = max(i for i, line in enumerate(log[:end]) if "processing task," in line)
        lines = [line for line in log[begin:] if line.startswith("L2SLOT ")][
            : row["slots"]
        ]
        result["routes"] = routes(lines)
    for before, end, step, decision in seen:
        obj = pages(name, end, step, n)
        if obj:
            result["states"][f"{end}-{step}"] = obj
    return result


trials = {
    p.stem: reduce_trial(json.loads(p.read_text())) for p in sorted(W.glob("*.result"))
}
(W / "trace.json").write_text(json.dumps(trials, indent=2) + "\n")
