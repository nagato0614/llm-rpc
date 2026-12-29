"""Validate completed measurements and save portable provenance without host paths."""

import json
import math
from pathlib import Path

from analyze import D, W, sha, source, summary

assert __debug__
runs = {p.stem: json.loads(p.read_text()) for p in W.glob("*.result")}
expected = ["D0", "R1a", "R1b", "R2b", "R2c", "R2d", "R2e", "R3", "R4", "R5", "R5b", "R5c", "R6", "R6b", "R6c", "R7", "R7b", "R7c", "R1long", "R6long"]
assert set(runs) == set(expected)
traces = json.loads((W / "trace.json").read_text())
assert set(traces) == set(expected)
refs = {}
for n in (256, 8192):
    tag, meta = source(n)
    refs[n] = {
        "input": meta["input_sha256"],
        "fixed": sha(tag.with_suffix(".ids")),
        "logits": sha(tag.with_suffix(".bin")),
        "session": meta["session"],
    }
for group in (
    "D0 R1a R1b R3 R4",
    "R2b R2d",
    "R2c R2e",
    "R6 R6b",
    "R5 R5b R5c",
    "R7 R7b R7c",
):
    assert len({runs[tag]["summary"]["sha256"] for tag in group.split()}) == 1
for tag in ("R5", "R7"):
    assert traces[tag]["routes"] == traces[tag + "c"]["routes"]
    assert traces[tag]["states"] == traces[tag + "c"]["states"]
hooks = {}
for tag, r in runs.items():
    record = r["summary"]
    n = record["n"]
    assert n == (8192 if "long" in tag else 256)
    assert bool(r["cache_n"]) == tag.startswith("R6")
    assert refs[n]["input"] == r["input_sha256"]
    assert refs[n]["fixed"] == r["fixed_sha256"] == sha(W / (tag + ".ids"))
    out, rows = summary(tag, n, "stable", record["sha256"])
    assert out == record
    assert (record["bit_equal"] == 1) == (record["sha256"] == refs[n]["logits"])
    assert all(math.isfinite(row["kl"]) and 0 <= row["tv"] <= 1 for row in rows)
    args = json.loads((W / (r["group"] + ".args.json")).read_text())
    hooks[Path(args["env"]["LD_PRELOAD"]).name] = args["hook"]
    assert (
        args["libs"]
        == json.loads((D / (refs[n]["session"] + ".args.json")).read_text())["libs"]
    )
    assert args["argv"][args["argv"].index("-ub") + 1] == "32"
files = {
    Path(p).name: h
    for h, p in (line.split() for line in (D / "hashes").read_text().splitlines())
}
assert len(files) == 13
evidence = {
    "reference": refs,
    "release": files,
    "hooks": hooks,
    "raw_sha256": {
        p.name: sha(p) for p in sorted((W / "raw").iterdir()) if p.is_file()
    },
}
assert len(evidence["raw_sha256"]) == 51
(W / "audit.json").write_text(json.dumps(evidence, indent=2) + "\n")
print("verified", len(runs), "stable trials")
