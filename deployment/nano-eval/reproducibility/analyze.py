import hashlib
import json
import math
import struct
import subprocess as sp
from pathlib import Path
from statistics import mean

W = Path(__file__).resolve().parent
D = W.parent / "long-lw-292233-l2"
raw = W / "raw"
raw.mkdir(exist_ok=True)
docs = W if (W / "L2-REFERENCE.md").exists() else W.parent
refdoc = (docs / "L2-REFERENCE.md").read_text()
prior = json.loads((docs / "L2-quality.json").read_text())
fields = [
    "id",
    "ps",
    "pc",
    "margin",
    "pgap",
    "rank",
    "ps_c",
    "needed",
    "shift",
    "kl",
    "js",
    "tv",
    "hs",
    "hc",
    "nll",
    "max_abs",
    "offset",
    "centered_rms",
    "top5",
    "equal",
    "s10",
    "c10",
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def source(n):
    tag = D / f"S-fixed-{n}"
    meta = json.loads(tag.with_suffix(".json").read_text())
    ids = json.loads(tag.with_suffix(".input").read_text())
    h = hashlib.sha256(struct.pack(f"<{n}I", *ids)).hexdigest()
    assert h == meta["input_sha256"] and h in refdoc
    for ext in (".ids", ".bin", ".input"):
        p = tag.with_suffix(ext)
        digest = sha(p)
        assert digest == meta["files"][p.name] and (ext == ".input" or digest in refdoc)
    assert (
        tag.with_suffix(".ids").read_bytes() == (D / f"prior/tf-S-{n}.ids").read_bytes()
    )
    assert meta["sampling"] == {"temperature": 0, "seed": 42, "ignore_eos": True}
    return tag, meta


def compare(tag, n, path):
    tmp = raw / (tag + ".tmp")
    s = D / f"S-fixed-{n}"
    with tmp.open("wb") as out:
        sp.run(
            [W / "rows-check", s.with_suffix(".bin"), path, s.with_suffix(".ids")],
            stdout=out,
            check=True,
        )
    tmp.replace(raw / tag)


def summary(tag, n, role, digest):
    rows = [
        dict(zip(fields, json.loads(line), strict=True))
        for line in (raw / tag).read_text().splitlines()
    ]
    assert len(rows) == {256: 128, 8192: 256}[n]
    for i, r in enumerate(rows):
        r.update(pos=i, dp=r["pc"] - r["ps"], flip=r["s10"][0][0] != r["c10"][0][0])
    k = len(rows)
    order = sorted(range(k), key=lambda i: -rows[i]["kl"])
    kl = [rows[i]["kl"] for i in order]
    flips = [r["pos"] for r in rows if r["flip"]]
    x = (k - 1) * 0.01
    j = int(x)
    a = mean(kl)
    p = kl[j] + (kl[j + 1] - kl[j]) * (x - j)
    d = mean(r["nll"] for r in rows)
    t = 1 - len(flips) / k

    def share(indices):
        return sum(rows[i]["kl"] for i in indices) / sum(kl) if sum(kl) else None

    out = {
        "mode": tag,
        "role": role,
        "n": n,
        "k": k,
        "kl": a,
        "p99": p,
        "max_kl": kl[0],
        "top1": t,
        "top5": mean(r["top5"] for r in rows),
        "nll": d,
        "ppl_ratio": math.exp(d),
        "bit_equal": sum(r["equal"] for r in rows) / (262144 * k),
        "mismatch": flips,
        "peak_index": order[0] if kl[0] else None,
        "worst5": order[:5] if kl[0] else [],
        "share1": share(order[:1]),
        "share5": share(order[:5]),
        "flip_share": share(flips),
        "passed": a <= 0.001 and p <= 0.01 and t >= 0.99 and abs(d) <= 0.01,
        "sha256": digest,
    }
    return out, rows


def offline():
    s, meta = source(256)
    source(8192)
    results = []
    for item in prior:
        name = item["mode"]
        p = D / f"{name}-fixed-256.bin"
        for ext in (".ids", ".input"):
            assert p.with_suffix(ext).read_bytes() == s.with_suffix(ext).read_bytes()
        h = sha(p)
        assert (
            h == item["logits_sha256"]
            and item["ref_sha256"] == meta["files"]["S-fixed-256.bin"]
        )
        if not (raw / name).exists():
            compare(name, 256, p)
        out, _rows = summary(name, 256, item["role"], h)
        for key in ("kl", "p99", "top1", "top5", "nll", "max_kl", "ppl_ratio"):
            assert abs(item[key] - out[key]) < 1e-10, (name, key, out[key], item[key])
        assert out["mismatch"] == item["mismatch"]
        results.append(out)
    assert len(results) == 31
    (W / "offline.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    offline()
