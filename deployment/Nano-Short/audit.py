"""Read-only inspection of a completed run. No server or generated-code execution."""

from pathlib import Path
from hashlib import sha256
import json, sys, re


def filehash(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def fingerprint(v):
    return sha256(
        json.dumps(v, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def inspect(d):
    meta = load(d / "meta.json")
    freeze = load(d / "freeze.json")
    ledger = load(d / "ledger.json")
    assert freeze["ledger"] == filehash(d / "ledger.json")
    assert freeze["grader"] == filehash(d / "grade.py")
    assert meta["protocol"] == filehash(d / "runtime.py")
    candidate = "l2-b8192"
    wide = candidate in meta["names"]
    assert meta["names"] == ["plain", "stable", "l2-original"] + (
        [candidate] if wide else []
    )
    if wide:
        ref = load(Path(__file__).parent / "references.json")
        assert meta["reference"] == ref and ref["ledger"] == freeze["ledger"]
        assert ref["grader"] == freeze["grader"] and ref["protocol"] == meta["protocol"]
        import copy

        expected = copy.deepcopy(meta["spec"]["l2-original"])
        expected["argv"][expected["argv"].index("-b") + 1] = "8192"
        expected["config"]["batch"] = 8192
        assert meta["spec"][candidate] == expected
    assert meta["order"] == [meta["names"], meta["names"][::-1]]
    assert len(set(q["id"] for b in ledger for q in b)) == 32
    assert [len(b) for b in ledger] == [16, 16]
    assert not (
        d / "plain-capacity.json"
    ).exists(), "Review capacity deviation separately"
    templates = set()
    pids = set()
    cache = set()
    signatures = {}
    counts = {}
    resources = []
    baseline = meta["spec"]["stable"]
    layer = meta["spec"]["l2-original"]
    assert baseline["argv"] == layer["argv"]
    assert {
        k
        for k in set(baseline["env"]) | set(layer["env"])
        if baseline["env"].get(k) != layer["env"].get(k)
    } == {"LD_LIBRARY_PATH", "NANO_LW", "NANO_LW_GPU", "LW_FACES"}
    assert (
        meta["spec"]["plain"]["provenance"]["sha"]
        == "cf11ccf42ac683a251039bb1353d98f52855d5b3"
    )
    for half, order in enumerate(meta["order"]):
        for name in order:
            folder = d / f"{half}-{name}"
            block = ledger[half]
            spec = meta["spec"][name]
            stamp = load(folder / "complete.json")
            assert all(filehash(folder / k) == v for k, v in stamp["files"].items())
            expected = fingerprint(
                [
                    spec,
                    meta["sources"],
                    meta["protocol"],
                    [(q["id"], q["request"], q["ids"]) for q in block],
                ]
            )
            assert stamp["identity"] == expected
            signatures[folder.name] = dict(
                identity=expected, manifest=filehash(folder / "complete.json")
            )
            launch = load(folder / "launch.json")
            if wide and name != candidate:
                assert signatures[folder.name] == ref["blocks"][folder.name]
                assert (
                    Path((folder / "reuse.txt").read_text()).parent.name == ref["run"]
                )
            elif not wide:
                assert not (folder / "reuse.txt").exists()
            assert "LW_CHECK" not in launch["env"] and "LD_PRELOAD" not in launch["env"]
            pids.add(launch["pid"])
            templates.add(filehash(folder / "template.json"))
            assert load(folder / "template.json")["chat_template"]
            argv = launch["argv"]
            assert all(
                launch["loaded"].get(p) == h
                for p, h in spec["libs"].items()
                if name != "plain"
            )
            assert all(spec["libs"][p] == h for p, h in launch["loaded"].items())
            assert launch["speculative"] == (name != "plain")
            if name == "plain":
                assert "--spec-type" not in argv and all(
                    "/nano-short-v1/build/bin/" in p for p in launch["loaded"]
                )
            for flag, value in {
                "-np": "1",
                "-t": "8",
                "-tb": "8",
                "-c": "534528",
                "-b": "8192" if name == candidate else "256",
                "-ub": "32",
                "-ctk": "q8_0",
                "-ctv": "q8_0",
                "--host": "127.0.0.1",
                "--moe-cache-mib": "5120",
                "--reasoning-effort": "low",
            }.items():
                assert argv[argv.index(flag) + 1] == value
            cache.add(argv[argv.index("--cache-disk") + 1])
            checks = load(folder / "inputs.json")
            assert list(checks) == [q["id"] for q in block]
            samples = load(folder / "samples.json")
            resource = load(folder / "resource.json")
            assert len(samples) > 1 and resource["peak"] == max(x[1] for x in samples)
            assert resource["oom"] == 0
            if not (folder / "reuse.txt").exists():
                resources.append(resource)
            log = (folder / "server.log").read_text(errors="replace")
            assert "truncated = 1" not in log
            chain = []
            for q in block:
                i = q["id"]
                req = q["request"]
                assert (
                    req["input"] == q["prompt"] and req["max_output_tokens"] == q["cap"]
                )
                assert (
                    req["temperature"] == 0
                    and req["seed"] == 42
                    and req["extra_params"]["cache_prompt"] is False
                )
                assert set(req) <= set(
                    "input model tools stream reasoning max_output_tokens seed temperature extra_params".split()
                )
                assert checks[i]["actual"] == q["ids"] and checks[i]["count"][
                    "input_tokens"
                ] == len(q["ids"])
                row = load(folder / (i + ".json"))
                events = load(folder / (i + ".events.json"))
                assert events[0][0] == row["ttft"] and events[-1][0] <= row["e2e"]
                assert events[-1][1]["response"] == row["response"]
                assert events[-1][1]["timings"] == row["timings"]
                assert row["input_hash"] == fingerprint(q["ids"])
                t = row["timings"]
                assert t["cache_n"] == 0 and t["prompt_n"] == len(q["ids"])
                assert 0 < t["predicted_n"] <= q["cap"]
                if name in ("l2-original", candidate):
                    assert (
                        row["lw"] is not None
                        and row["lw"] + row["normal"] == t["prompt_n"]
                    )
                chain.append(fingerprint([chain[-1:] or [], i, row]))
            assert chain == stamp["history"]
            counts[folder.name] = len(chain)
    if meta.get("correction"):
        archive = d / "diagnostic-lw-check"
        assert filehash(archive / "meta.json") == meta["correction"]["prior_meta"]
        old = load(archive / "meta.json")
        assert old["spec"]["l2-original"]["env"].pop("LW_CHECK") == "1"
        assert old["spec"] == meta["spec"]
        assert filehash(archive / "ledger.json") == freeze["ledger"]
        for h in range(2):
            for a in ["plain", "stable"]:
                for q in ledger[h]:
                    i = q["id"]
                    assert (
                        load(archive / "grades.json")[i][a]["status"]
                        == load(d / "grades.json")[i][a]["status"]
                    )
            diagnostic = archive / f"{h}-l2-original"
            stamp = load(diagnostic / "complete.json")
            assert len(stamp["history"]) == 16
            assert all(filehash(diagnostic / k) == v for k, v in stamp["files"].items())
            assert load(diagnostic / "launch.json")["env"]["LW_CHECK"] == "1"
    assert len(pids) == len(cache) == 2 * len(meta["names"]) and len(templates) == 1
    if wide:
        assert sorted(templates) == ref["templates"]
    summary = load(d / "summary.json")
    end = load(d / "end.json")
    assert end["restored"] and not end["snapshot"]["server"]
    assert summary["count"] == 32 * len(meta["names"]) and all(
        summary["gates"].values()
    )
    assert 0 < end["elapsed"] <= (1800 if wide else 10800)
    assert sum(r["seconds"] for r in resources) <= end["elapsed"] + 1
    return dict(
        run=d.name,
        counts=counts,
        ledger=freeze["ledger"],
        protocol=meta["protocol"],
        grader=filehash(Path(__file__).parent / "grade.py"),
        templates=sorted(templates),
        elapsed=end["elapsed"],
        blocks=signatures,
    )


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
