from policy import limit, INITIAL
import csv, difflib
from runtime import read, save, digest, validate, Path
from grade import grade


def pairs(rows, a, b, lw=False):
    groups = {"両正解": [], a + "のみ": [], b + "のみ": [], "両誤答": []}
    for i, v in rows.items():
        x, y = v[a], v[b]
        if "missing" in (x["status"], y["status"]):
            continue
        if lw and not (x.get("lw") or y.get("lw")):
            continue
        groups[
            ["両誤答", b + "のみ", a + "のみ", "両正解"][
                2 * (x["status"] == "pass") + (y["status"] == "pass")
            ]
        ].append(i)
    return groups


def csvfile(p, rows):
    if not rows:
        return
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def collect(d, bank, names):
    rows = {}
    problems = []
    for half, block in enumerate(bank):
        for q in block:
            i = q["id"]
            rows[i] = {}
            for a in names:
                folder = d / f"{half}-{a}"
                p = folder / (i + ".json")
                row = read(p) if p.exists() else None
                item = grade(q, row)
                if row:
                    try:
                        validate(q, row)
                    except Exception as e:
                        problems.append([a, i, str(e)])
                        item["status"] = "missing"
                    item.update(
                        {
                            k: row[k]
                            for k in [
                                "ttft",
                                "e2e",
                                "lw",
                                "normal",
                                "reason",
                                "input_hash",
                            ]
                            if k in row
                        }
                    )
                    item.update(row.get("timings", {}))
                    if row.get("lw") == 0 and 36 < len(q["ids"]) <= 68:
                        item["reason"] = (
                            f'末尾32+4を分離すると先頭{len(q["ids"])-36}行。各部分がubatch 32以下'
                        )
                    if row.get("lw") and row.get("normal") == 36:
                        item["reason"] = (
                            "チェックポイント境界により末尾32+4行は通常経路"
                        )
                rows[i][a] = item
    return rows, problems


def render(d, bank, names, elapsed, tests, restored):
    rows, issues = collect(d, bank, names)
    previous = d / "grades.json"
    if previous.exists():
        save(d / ("grades-" + digest(read(previous))[:12] + ".json"), read(previous))
    save(previous, rows)
    flat = [dict(id=i, profile=a, **v) for i, r in rows.items() for a, v in r.items()]
    csvfile(d / "answers.csv", flat)
    valid = [v for v in flat if v["status"] != "missing"]
    expected = 32 * len(names)
    baseline = names == ["plain", "stable", "l2-original"]
    stats = []
    res = []
    md = [
        "# Nano-Short v1 自由生成比較",
        "",
        f"有効 {len(valid)}/{expected} 件。計測 {elapsed:.1f} 秒。L2の数値品質はFAILを維持。",
        "",
        "|構成|分野|正解/有効|正答率|欠測|上限到達|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for a in names:
        for cat in ["G", "H", "M", "R", "T", "J", "全体", "LW実行"]:
            if cat == "LW実行" and not any(
                "lw" in v and v["profile"] == a for v in flat
            ):
                continue
            sub = [
                v
                for v in flat
                if v["profile"] == a
                and (
                    cat == "全体"
                    or v["id"][0] == cat
                    or (cat == "LW実行" and v.get("lw"))
                )
            ]
            use = [v for v in sub if v["status"] != "missing"]
            n = len(use)
            ok = sum(v["status"] == "pass" for v in use)
            cap = sum(v.get("capped", False) for v in use)
            rate = ok / n if n else None
            pct = f"{100*rate:.1f}%" if n else "—"
            stats.append(
                dict(
                    profile=a,
                    category=cat,
                    correct=ok,
                    n=n,
                    rate=rate,
                    missing=len(sub) - n,
                    cap=cap,
                )
            )
            md.append(f"|{a}|{cat}|{ok}/{n}|{pct}|{len(sub)-n}|{cap}|")
        for h in range(2):
            p = d / f"{h}-{a}" / "resource.json"
            if p.exists():
                res.append(dict(profile=a, half=h, **read(p)))
    csvfile(d / "scores.csv", stats)
    csvfile(d / "resources.csv", res)
    md += [
        "",
        "## 速度と資源",
        "",
        "|構成|新規入力|確定生成|Prefill tok/s|Decode全確定 tok/s|Decode初回除外 tok/s|平均TTFT秒|平均E2E秒|VRAM最大MiB|Swap増分最大MiB|OOM件数|",
        "|---|" + "---:|" * 10,
    ]
    speeds = {}
    for a in names:
        s = [v for v in valid if v["profile"] == a]
        rs = [r for r in res if r["profile"] == a]
        if not s or not rs:
            continue
        total = lambda k: sum(v[k] for v in s)
        x = [
            total("prompt_n"),
            total("predicted_n"),
            round(1000 * total("prompt_n") / total("prompt_ms"), 3),
            (
                round(1000 * total("predicted_n") / total("predicted_ms"), 3)
                if total("predicted_ms")
                else None
            ),
            (
                round(1000 * (total("predicted_n") - len(s)) / total("predicted_ms"), 3)
                if total("predicted_ms")
                else None
            ),
            round(total("ttft") / len(s), 3),
            round(total("e2e") / len(s), 3),
            max(v["peak"] for v in rs),
            max(v["swap_delta"] for v in rs),
            sum(v["oom"] for v in rs),
        ]
        speeds[a] = dict(
            zip(
                "input output prefill decode_all decode ttft e2e vram swap oom".split(),
                x,
            )
        )
        md.append("|" + a + "|" + "|".join(map(str, x)) + "|")
    csvfile(d / "speeds.csv", [dict(profile=k, **v) for k, v in speeds.items()])
    md += [
        "",
        "## 問題ごとの判定",
        "",
        "|ID|" + "|".join(names) + "|LW行/通常行|",
        "|---|" + "---|" * len(names) + "---|",
    ]
    for i, r in rows.items():
        b = r[names[-1]]
        md.append(
            "|"
            + i
            + "|"
            + "|".join(
                v["status"] + (" 上限" if v.get("capped") else "") for v in r.values()
            )
            + "|"
            + str(b.get("lw", "—"))
            + "/"
            + str(b.get("normal", "—"))
            + "|"
        )
    md += ["", "## LW実行の内訳", ""]
    for label, selection in [
        ("実行", [v for v in valid if v["profile"] == names[-1] and v.get("lw")]),
        (
            "未実行",
            [v for v in valid if v["profile"] == names[-1] and v.get("lw") == 0],
        ),
        (
            "不明",
            [v for v in valid if v["profile"] == names[-1] and v.get("lw") is None],
        ),
    ]:
        md.append(
            f"- {label} {len(selection)}問　" + ", ".join(v["id"] for v in selection)
        )
    ps = {}
    for a, b in [(names[0], names[1])] + [(a, names[-1]) for a in names[:-1]]:
        for lw in ([False, True] if b == names[-1] else [False]):
            groups = pairs(rows, a, b, lw)
            title = a + " 対 " + b + (" LW実行のみ" if lw else " 共通有効")
            ps[title] = groups
            md += ["", f"### {title} {sum(map(len,groups.values()))} 問", ""]
            for k, g in groups.items():
                md.append(f"- {k} {len(g)}件　" + ", ".join(g))
        with (d / f"{a}-{b}.diff").open("w") as f:
            for i, r in rows.items():

                def answer(n):
                    return (
                        r[n].get("answer", "")
                        + "\n"
                        + str(r[n].get("calls", []))
                        + "\n"
                    ).splitlines(True)

                f.writelines(
                    difflib.unified_diff(answer(a), answer(b), a + "/" + i, b + "/" + i)
                )
    md += ["", "## 誤呼出・検索誤り・上限到達", ""]
    for v in valid:
        if v.get("capped") or (v["id"][0] in "TR" and v["status"] == "fail"):
            md.append(
                f"- {v['profile']} {v['id']} {v['status']} "
                + ("上限 " if v["capped"] else "")
                + repr((v["answer"], v["calls"]))
            )
    replay = rows == collect(d, bank, names)[0]
    templates = [
        digest(read(p)) for p in d.glob("[01]-*/template.json") if ".old-" not in str(p)
    ]
    gates = dict(
        speed_path=all(
            "LW_CHECK" not in read(p)["env"] for p in d.glob("[01]-l2-*/launch.json")
        ),
        templates=len(templates) == 2 * len(names) and len(set(templates)) == 1,
        full=len(valid) == expected,
        time=0 < elapsed <= limit(d),
        measurements=not issues
        and len(res) == 2 * len(names)
        and all(r["peak"] > 0 and not r["oom"] for r in res),
        tests=tests,
        replay=replay,
        restored=restored,
        known_routes=all(
            v.get("lw") is not None for v in valid if v["profile"].startswith("l2-")
        ),
        identity=all(
            (d / f"{h}-{a}" / "complete.json").exists() for h in range(2) for a in names
        ),
    )
    if names[-1] == "l2-b8192" and gates["full"] and gates["identity"]:
        from transfers import summarize

        for name in names[2:]:
            data = summarize(d, name)
            csvfile(d / (name + "-transfers.csv"), data)
            save(d / (name + "-transfers.json"), data)
    decision = (
        "登録条件を満たす"
        if baseline and limit(d) == INITIAL and all(gates.values())
        else (
            "登録済み基準との候補比較"
            if limit(d) != INITIAL and all(gates.values())
            else "試験版"
        )
    )
    md += [
        "",
        "## 判定",
        "",
        decision,
        str(gates),
        "",
        "Pは公式標準演算で投機なし。SとBはFS、MTP-1。PとSの差は複数の設定を含むため単一の最適化に帰属できない。少数標本から同等性を推定しない。B全件は構成としての観測で、LWの品質判断にはLW実行ペアだけを使う。",
        "速度はサーバーの入力・確定生成の総数を合計秒で除算。Decodeは全確定数での比率と、サーバー定義に合わせて各応答の初回1トークンを除いた比率を併記。TTFTは最初の生成イベント、E2Eはストリーム終了まで。VRAMとSwapはホスト全体の標本値。",
    ]
    if (d / "diagnostic-lw-check").exists():
        old = read(d / "diagnostic-lw-check" / "budget.json")["used"]
        md += [
            "",
            "## 初回Bの分離",
            "",
            f"最初のBのみ品質診断LW_CHECKが有効だったため、利用者の指示で両ブロックを再実行。初回P→S→診断B、診断B→S→Pの後、B前半→B後半を測定した。比較対象はP/S各32件と再測定B32件。診断32件は除外し、累計時間には初回の{old:.1f}秒も含む。P/Sは再生成していない。温度・時間帯などの順序効果を相殺できていない。",
        ]
    summary = dict(
        status=decision,
        elapsed=elapsed,
        count=len(valid),
        scores=stats,
        speeds=speeds,
        pairs=ps,
        issues=issues,
        gates=gates,
    )
    save(d / "summary.json", summary)
    (d / "REPORT.md").write_text("\n".join(md) + "\n")
    (d / "CHAT.md").write_text(
        f"{decision}。有効{len(valid)}/{expected}件、{elapsed:.1f}秒。"
        + " ".join(
            f"{v['profile']} {v['correct']}/{v['n']}"
            for v in stats
            if v["category"] == "全体"
        )
        + "。少数標本。既存L2数値品質FAILを維持。\n"
    )
    print((d / "CHAT.md").read_text(), flush=True)
