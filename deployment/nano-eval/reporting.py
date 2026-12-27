"""Generate the public-safe chat summary from numeric results."""
from datetime import datetime, timezone, timedelta
import re

import data

JST = timezone(timedelta(hours=9))


def stamp(value):
    return datetime.fromtimestamp(value,JST).strftime("%Y-%m-%d %H:%M:%S")


def render(summary):
    history = summary.get("history",{})
    agent = summary.get("agent",{})
    versions = agent.get("versions",[])
    rows = agent.get("requests",[])
    stages = summary["stages"]
    lines = [
        "# Nano評価｜夜明けの灯台",
        "目的　推論速度・生成量・開発効率・成果物品質",
        "Linux Ryzen 7 3700X / RTX A4000 16GB / RAM 62.74GiB / Nano MXFP4 / KV q8_0",
        f"版 {summary['commit'][:12]}　B＋Prefill Shortcut　入力上限100K",
        f"実行ID {summary['id']}　{stamp(summary['start'])}〜{stamp(summary['end'])} JST",
        "正式入口 ./evaluate-nano.sh --full",
        f"完走 {summary['complete']}　総合 {summary['decision']}",
        "",
        "## 工程",
    ]
    for name, stage in stages.items():
        lines.append(f"{name}　{stage['status']}　{stage.get('action','新規')} {stage.get('reason','')}")
    for level in range(5):
        subset = [r for r in summary.get("rows",[]) if r["level"]==level]
        if not subset:
            continue
        counts = {k:sum(r["status"]==k for r in subset) for k in sorted({r["status"] for r in subset})}
        scope = "参考" if any(r.get("reference_only") for r in subset) else "正式条件"
        lines.append(f"L{level} {scope} "+" ".join(f"{k} {v}" for k,v in counts.items()))
    samples = summary.get("samples",[])
    if samples:
        lines.append("取得 "+", ".join(f"{k} {sum(s['action']==k for s in samples)}" for k in ("new","reuse","rerun"))+"　条件・反復別の依存キーと成果物を検査")
    lines.extend(["目標 Prefill 250 / Decode 40 tok/s。L0・L1・品質未合格時のL4は採用対象外。",
                  "", "## 前回と今回", "|項目|前回|今回|","|---|---:|---:|"])
    def cell(key,now=None,fmt=",.0f"):
        before = history.get(key)
        return "|".join(format(v,fmt) if v is not None else "N/A" for v in (before,now))
    current = {key:sum(r[key] for r in rows) if rows else None for key in ("input","cached","generated")}
    if rows:
        if all(r.get("timings") for r in rows):
            current.update(prefill=sum(r["timings"]["prompt_ms"] for r in rows)/1000,
                           decode=sum(r["timings"]["predicted_ms"] for r in rows)/1000)
            current["prefill_tps"] = (current["input"]-current["cached"])/current["prefill"]
            current["decode_tps"] = current["generated"]/current["decode"]
        current.update(new=current["input"]-current["cached"],reuse=current["cached"]/current["input"],
                       requests=len(rows),elapsed=versions[-1]["elapsed"] if versions else agent.get("elapsed"))
    if current.get("elapsed"):
        current["efficiency"] = current["generated"]/current["elapsed"]
    for key,label,fmt in (("requests","推論件数",",d"),("input","累計入力",",d"),("new","新規入力",",d"),
                          ("cached","再利用",",d"),("reuse","再利用率",".2%"),("generated","生成",",d"),
                          ("prefill","Prefill秒",",.2f"),("prefill_tps","Prefill tok/s",".2f"),
                          ("decode","Decode秒",",.2f"),("decode_tps","Decode tok/s",".2f"),
                          ("elapsed","全経過秒",",.2f"),("efficiency","実効 tok/s",".2f"),
                          ("tools","ツール",",d"),("tool_s","ツール秒",".2f"),("failed","コマンド失敗",",d")):
        lines.append(f"|{label}|{cell(key,current.get(key),fmt)}|")
    first = next((v for v in versions if v["passed"]==32),None)
    if agent.get("limit"):
        lines.append(f"|打ち切り|N/A|{agent['limit']}（提出未完了）|")
        if agent.get("scope"):
            lines.append("今回の経過は準備・復旧を含む工程時間。")
        if "partial_st" in agent:
            lines.append(f"|中間版ST|N/A|{agent['partial_st']}/32（参考）|")
    lines.extend([f"|Reasoning・回答・Tool Call|N/A|N/A|",
                  f"|Unknown|{cell('unknown',current.get('generated'),',d')}|",
                  f"|TTFT・E2E|N/A|{sum(r['e2e'] for r in rows):.2f}秒（E2E計）|" if rows else "|TTFT・E2E|N/A|N/A|",
                  f"|修正回数|N/A|{len(versions)-1 if versions else 'N/A'}|",
                  f"|初回ST|N/A|{versions[0]['passed'] if versions else 'N/A'}/32|",
                  f"|最終ST|32/32（申告）|{versions[-1]['passed'] if versions else 'N/A'}/32|",
                  f"|初回全件合格まで|N/A|{round(first['elapsed']) if first else 'N/A'}秒・{first['generated'] if first else 'N/A'}生成|",
                  "手動項目は別判定。前回のST実行履歴・初回合格時刻は未記録。生成種別の計数がないため全量Unknown。",
                  "","## 生成量と試算"])
    if history:
        count = history["generated"]
        if "history_start" in summary:
            lines.append(f"前回 {stamp(summary['history_start'])}〜{stamp(summary['history_end'])} JST")
        if history.get("decode_tps_stats"):
            stats = history["decode_tps_stats"]
            lines.append("Decode速度 P50/P95/P99/最大 "+" / ".join(f"{stats[k]:.2f}" for k in ("p50","p95","p99","maximum")))
        largest = history["largest_edit"]
        lines.extend([f"前回 {history['requests']}件の生成数・時刻が一致。最大の編集要求は{largest:,}生成（{largest/count:.1%}）。",
                      f"コマンド別推定　編集 {history['phases'].get('edit',0):,}、試験 {history['phases'].get('test',0):,}。各応答を直後の操作で分類。",
                      f"新規入力 {history['new']:,} と処理外 {history['elapsed']-history['prefill']-history['decode']:.1f}秒を固定。Prefill 250での全経過試算"])
        overhead = history["elapsed"]-history["prefill"]-history["decode"]+history["new"]/250
        lines.append(" / ".join(f"Decode {speed} → {overhead+count/speed:,.0f}秒" for speed in (50,60,80)))
        lines.append(f"生成20%減・Decode 50 → {overhead+count*.8/50:,.0f}秒。優先順は長い編集応答の削減、Decode、Prefill。")
    if rows:
        big = sorted((r["generated"] for r in rows),reverse=True)[:3]
        lines.append(f"今回の生成上位3件は{sum(big):,}（{sum(big)/current['generated']:.1%}）。")
        lines.append(f"今回の最大入力 {max(r['input'] for r in rows):,}、KV再利用0の要求 {sum(r['cached']==0 for r in rows)}件。")
    if history:
        lines.append(f"前回はテスト関連コマンド {history['test']}件、失敗 {history['test_failed']}件（操作名による推定）。")
    lines.extend(["時刻照合はツール終了から開始へ修正し再検査。過去のTTFT・リクエストE2Eは取得不能。",
                  "結果 "+summary["path"]])
    text = "\n".join(lines)+"\n"
    data.require(len(text)<=3000 and not re.search(r"(?i)Bearer\s|sk-|api_key|\bNaN\b|\bInfinity\b|BEGIN .*KEY",text),"report safety")
    return text
