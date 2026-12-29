"""Summarize layerwise transfer counters from completed, text-only requests."""

from audit import load
from pathlib import Path
import re, csv, sys


def summarize(d, name="l2-original"):
    result = []
    for half, block in enumerate(load(d / "ledger.json")):
        folder = d / f"{half}-{name}"
        log = (folder / "server.log").read_text(errors="replace")
        by_request = re.split(r"^LWREQUEST ", log, flags=re.M)[1:]
        assert len(by_request) == len(block)
        assert "LW_CHECK" not in load(folder / "launch.json")["env"]
        for q, s in zip(block, by_request):
            value = load(folder / (q["id"] + ".json"))
            n = int(s.split()[0])
            assert n == len(q["ids"])
            windows = len(value["spans"])
            dma = [line.split() for line in s.splitlines() if line.startswith("WDMA ")]
            stats = [
                line.split() for line in s.splitlines() if line.startswith("WSTAT ")
            ]
            assert windows == s.count("LWEND ") == s.count("WRESET ")
            assert len(dma) == len(stats) == windows * 28
            assert all(x[2] == "0" for x in dma)
            widths = [int(x[0]) for x in value["spans"]]
            assert (
                sum(widths) == value["lw"]
                and sum(int(x[-1]) for x in stats) == windows * 45696 * 2**20
            )
            limit = int(s.split()[3])
            if name == "l2-b8192":
                assert limit == 8192
                if q["id"] == "R1":
                    assert widths == [8156]
            result.append(
                dict(
                    id=q["id"],
                    input=n,
                    lw=value["lw"],
                    normal=value["normal"],
                    windows=windows,
                    limit=limit,
                    widths=widths,
                    loads=len(dma),
                    expert_MiB=sum(int(x[-1]) for x in stats) / 2**20,
                    dma_ms=sum(float(x[3]) for x in dma),
                    prompt_ms=value["timings"]["prompt_ms"],
                    pp=n * 1000 / value["timings"]["prompt_ms"],
                )
            )
    return result


if __name__ == "__main__":
    d = Path(sys.argv[1])
    rows = summarize(d)
    with (d / "transfers.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print([v for v in rows if v["input"] >= 2000])
