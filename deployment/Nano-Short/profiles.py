"""Distinguish L2 quality diagnostics from the unmodified SWEEP speed path."""

import copy, shutil
from runtime import read, save, sha, Path

C = "l2-b8192"
B = "l2-original"
switches = {"NANO_LW": "1", "NANO_LW_GPU": "1", "LW_FACES": "1"}


def effective(raw):
    spec = copy.deepcopy(raw)
    for name, entry in spec.items():
        if entry["config"]["kind"] != "layerwise":
            continue
        env = entry["env"]
        # runtime.specs imports the archived L2 launch. SWEEP enables the
        # read-back and memcmp only in quality runs. Even "0" would enable it.
        env.pop("LW_CHECK", None)
        if name == B:
            assert all(env[k] == v for k, v in switches.items())
            assert "LD_PRELOAD" not in env
            assert entry["argv"] == spec["stable"]["argv"]
    if C in spec:
        expected = copy.deepcopy(spec[B])
        expected["config"]["batch"] = 8192
        assert spec[C] == expected
        argv = spec[C]["argv"]
        assert argv[argv.index("-b") + 1] == "256"
        argv[argv.index("-b") + 1] = str(expected["config"]["batch"])
        print("C: -b 8192 (LW max 8192), -ub 32, FSM1, LW_CHECK absent", flush=True)
    return spec


def separate_diagnostic(d, meta, spec, bank, check, identity):
    assert meta["names"] == ["plain", "stable", B]
    assert meta["spec"][B]["env"]["LW_CHECK"] == "1"
    assert effective(meta["spec"]) == spec and "LW_CHECK" not in spec[B]["env"]
    assert (
        read(d / "end.json")["restored"] and read(d / "budget.json")["started"] is None
    )
    assert sha(d / "ledger.json") == read(d / "freeze.json")["ledger"]
    for h, block in enumerate(bank):
        for name in meta["names"]:
            folder = d / f"{h}-{name}"
            assert check(folder, identity(meta["spec"][name], block), block), folder
    archive = d / "diagnostic-lw-check"
    archive.mkdir()
    for p in list(d.iterdir()):
        if p.is_file():
            shutil.copy2(p, archive / p.name)
    for h in range(2):
        folder = d / f"{h}-{B}"
        folder.rename(archive / folder.name)
    for f in ["grades.json", "summary.json", "CHAT.md", "REPORT.md", "end.json"]:
        if (d / f).exists():
            (d / f).rename(archive / f)
    for f in ["REPORT.md", "CHAT.md"]:
        if (archive / f).exists():
            old = (archive / f).read_text().replace("登録条件を満たす", "登録対象外")
            (archive / f).write_text(
                "診断用LW_CHECKが有効だったため正式比較から除外。\n\n" + old
            )
    if (archive / "summary.json").exists():
        summary = read(archive / "summary.json")
        summary.update(status="診断用、登録対象外")
        summary["gates"]["speed_path"] = False
        save(archive / "summary.json", summary)
    meta.update(
        spec=spec,
        limit=10800,
        target=5400,
        correction=dict(
            reason="Remove diagnostic GPU readback; rerun only B as authorized",
            prior_seconds=read(archive / "budget.json")["used"],
            prior_meta=sha(archive / "meta.json"),
        ),
    )
    for f in [
        "main.py",
        "profiles.py",
        "policy.py",
        "report.py",
        "test_management.py",
        "progress.py",
    ]:
        shutil.copy2(f, d / f)
    save(d / "meta.json", meta)
    print("Archived both diagnostic blocks. Reusing all P and S outputs.", flush=True)
