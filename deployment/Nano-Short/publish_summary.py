"""Export aggregates and version pins only after checking raw local evidence."""

from audit import inspect, load, filehash, fingerprint, Path
import sys, json


def make(d):
    receipt = inspect(d)
    summary = load(d / "summary.json")
    meta = load(d / "meta.json")
    grades = load(d / "grades.json")
    orig = [load(p) for p in d.glob("grades-*.json")]
    assert orig and all(
        all(
            grade[i][a]["status"] == data["status"]
            for i, row in grades.items()
            for a, data in row.items()
        )
        for grade in orig
    )
    for a in ["plain", "stable"]:
        receipt[a] = fingerprint(meta["spec"][a])
    receipt["stable_version"] = "FSM1-" + receipt["stable"][:12]
    names = meta["names"]
    score = summary["scores"]
    md = [
        "# Nano-Short v1 初回基準構築",
        "",
        f"実行 {d.name}。有効96応答、診断32応答を含む累積実機時間 {receipt['elapsed']:.1f} 秒。前半 P→S→診断B、後半 診断B→S→P。診断付きのBは除外し、同一問題でB前半→B後半だけを再測定した。実施順による影響は残る。Pは公式cf11ccf42、Sは {receipt['stable_version']}、Bは未修正単面LW。全構成ctx 534528、batch 256、ubatch 32。",
        "",
        "|構成|正解|正答率|新規入力|確定生成|Prefill|Decode 全確定|Decode 初回除外|平均TTFT秒|平均E2E秒|VRAM MiB|Swap増 MiB|OOM|",
        "|---|" + "---:|" * 12,
    ]
    for a in names:
        item = next(r for r in score if r["profile"] == a and r["category"] == "全体")
        v = summary["speeds"][a]
        md.append(
            f"|{a}|{item['correct']}/32|{item['rate']:.1%}|"
            + "|".join(
                str(v[k])
                for k in "input output prefill decode_all decode ttft e2e vram swap oom".split()
            )
            + "|"
        )
    md += [
        "",
        "速度はtok/s。Decode初回除外は各要求の最初のトークンをPrefill側に数えるサーバーの定義。メモリはホストの標本値。",
        "",
        "|分野|P|S|B|",
        "|---|---:|---:|---:|",
    ]
    for cat, title in zip(
        "GHMRTJ", ["GSM8K", "HumanEval pass@1", "MMLU", "長文検索", "ツール", "JSON"]
    ):
        cells = [f"{v['correct']}/{v['n']}" for v in score if v["category"] == cat]
        md.append("|" + title + "|" + "|".join(cells) + "|")
    md += ["", "|共通有効|両正解|左のみ|右のみ|両誤答|", "|---|---:|---:|---:|---:|"]
    for k, groups in summary["pairs"].items():
        md.append(
            "|"
            + k
            + " "
            + str(sum(map(len, groups.values())))
            + "問|"
            + "|".join(str(len(x)) for x in groups.values())
            + "|"
        )
    md += ["", "|問題ID|P|S|B|LW行|通常行|", "|---|---|---|---|---:|---:|"]
    for i, row in grades.items():
        b = row["l2-original"]
        md.append(
            "|"
            + i
            + "|"
            + "|".join(
                ("○" if row[n]["status"] == "pass" else "×")
                + (" 上限" if row[n]["capped"] else "")
                for n in names
            )
            + f"|{b['lw']}|{b['normal']}|"
        )
    md += [
        "",
        "Pを固定参照、Sを版付き常用基準として登録。正式登録は環境と採点の再現性に対する判定。L2の数値品質FAILを維持し、配備や閾値は変更しない。LW実行の比較には実行行数が正のペアのみを使用する。P対SはMTPや演算など複数の差を含み、単独の最適化の効果とはいえない。少数標本で品質同等性は判定できない。",
        "",
        "既存の276.30 tok/sは別条件。今回のBは8K入力でも最大256行で分割して単面処理する。ツールの引数は凍結した値との完全一致を採用し、会議室の接頭辞など意味が近い文字列も区別する。",
        "",
        "個別回答・入力列・ログ・差分・実行環境は専用領域のruns配下に保管。公開対象は集計と問題ID、照合用ハッシュに限定した。",
    ]
    from transfers import summarize

    rows = summarize(d)
    md += [
        "",
        "## Bの長文検索と転送実績",
        "",
        "|問題|入力|LW行|通常行|LW回数|転送件数|転送 GiB|DMA合計秒|入力秒|Prefill tok/s|",
        "|---|" + "---:|" * 9,
    ]
    for v in rows:
        if v["input"] >= 2000:
            md.append(
                f"|{v['id']}|{v['input']}|{v['lw']}|{v['normal']}|{v['windows']}|{v['loads']}|{v['expert_MiB']/1024:.1f}|{v['dma_ms']/1000:.2f}|{v['prompt_ms']/1000:.2f}|{v['pp']:.2f}|"
            )
    md += [
        "",
        "DMA時間は各イベントの合計で、実行経路全体から短縮できる時間を直接示す値ではない。入力幅の比較には[保存済みSWEEP](https://github.com/nagato0614/llm-rpc/blob/67671897d9d03c4d055df65bf8121e0e72cc2ac0/deployment/nano-eval/SWEEP.md)も参照。今回は従来の速度条件に合わせて検証用のGPU読み戻しを無効にした。元の診断用回答を含む128応答はローカルに保存。",
    ]
    return receipt, "\n".join(md) + "\n"


if __name__ == "__main__":
    receipt, md = make(Path(sys.argv[1]))
    Path("references.json").write_text(json.dumps(receipt, indent=2) + "\n")
    Path("RESULTS.md").write_text(md)
