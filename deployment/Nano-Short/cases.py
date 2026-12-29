import hashlib, json, subprocess
from pathlib import Path
from public import prepare

notes = """パスを連結する前に基準ディレクトリを確定する。相対パスは作業場所を変えると別のファイルを指す。
転送元の更新時刻だけで同一性を判断できない。時刻の精度はファイルシステムごとに異なる。
アーカイブの展開では先に格納名の一覧を読む。絶対パスや親へ遡る要素が見つかった場合は処理を中止する。
リンクの参照先が循環する場合に備えて走査済みの装置番号と索引番号を対で保存する。
圧縮率が高いデータを一括で展開するとメモリが不足する。読み込み単位と累計の両方を制限する。
受信側が遅いと送信待ちの要素が増える。待ち行列が満杯になった時点で生産側を止める。
書き込みが完了してから一時名を正式名に変更する。異なるボリュームへの移動では原子性を保証できない。
入力末尾に改行がない場合も最後の行を処理する。空行と終端を区別できる戻り値を定義する。
文字列をバイト境界で切り出すと多バイト文字が分断される。未確定の断片を次の読み出しに引き継ぐ。
再帰の深さを抑えるため未処理の項目をスタックに積む。幅優先なら取り出し順を反転する。
読み取り専用の共有資源と要求単位の可変状態を分ける。キャンセル後も後続の要求に影響させない。
例外の連鎖を保存すれば失敗した変換と元の入力障害を区別できる。公開ログには機密値を含めない。
時刻の差は単調増加する時計で測る。日付をまたぐ表示だけに現地の時刻帯を適用する。
接続の終了を検出したら未送信データの扱いを記録する。確認応答がない更新の再送には重複排除が必要になる。
比較用の文字列は正規化し、表示用の表記は保持する。濁点の結合方法が異なる名前も試験に含める。
索引の初期化は利用直前まで遅らせる。複数の読者が同時に到着した場合は初回だけ排他制御する。
探索の順序を明示しない場合は環境によって列挙結果が変わる。再現試験では並べ替えの基準を固定する。
権限の継承を検証するため所有者とグループを別々に確認する。既存ファイルの上書きにも同じ規則を適用する。
区切り文字を含む名前は引用符で囲む。入れ子の引用符を復元した後に列の型を検証する。
診断カウンタは開始時の値を保存し終了時との差を求める。途中でリセットされた区間を集計から外す。""".splitlines()


def corpus(name):
    url = f"https://raw.githubusercontent.com/python/cpython/49965601d6afedafe47cc85556d99b7a24981051/Lib/{name}.py"
    path = Path("data") / (name + ".txt")
    if not path.exists():
        path.write_bytes(
            subprocess.check_output(["curl", "-fsSL", "--retry", "2", url])
        )
    lines = path.read_text().splitlines()
    return dict(
        url=url,
        license="PSF-2.0",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        sections=[
            notes[i] + "\n" + "\n".join(lines[70 * i : 70 * i + 70]) for i in range(20)
        ],
    )


def retrieval(q, count):
    k = int(q["id"][1:])
    sections = q["doc"]["sections"]

    def render(n):
        body = "\n".join(sections)[:n].rsplit("\n", 1)[0].splitlines()
        a, b = q["key"], q["dummy"]
        target = "青葉" + str(17 + k)
        other = "青葉" + str(18 + k)
        body.insert(
            len(body) // 2, f"【{target}】中継符号={a[0] if len(a)>1 else b[0]}"
        )
        body.insert(1, f"【{target}】監査ID={a[0] if len(a)==1 else b[0]}")
        body.insert(
            len(body) // 3, f"【{other}】監査ID={b[1]} 中継符号={b[0]} 終端符号={b[2]}"
        )
        body.append(f"【{target}】終端符号={a[-1] if len(a)>1 else b[2]}")
        question = (
            "監査IDだけ"
            if len(a) == 1
            else "中継符号と終端符号をこの順に空白で区切って"
        )
        return (
            "運用資料と実装抜粋\n"
            + "\n".join(body)
            + f"\n資料から【{target}】の{question}出力してください。説明不要。"
        )

    lo, hi = 200, len("\n".join(sections))
    candidates = []
    while lo <= hi:
        n = (lo + hi) // 2
        s = render(n)
        z = count(s)
        candidates.append((abs(z - q["target"]), s))
        if z < q["target"]:
            lo = n + 1
        else:
            hi = n - 1
    delta, s = min(candidates)
    assert delta < q["target"] * 0.035, delta
    return s


def tool(name, desc, **fields):
    return dict(
        type="function",
        name=name,
        description=desc,
        parameters=dict(
            type="object",
            properties={k: dict(type=v) for k, v in fields.items()},
            required=list(fields),
            additionalProperties=False,
        ),
    )


def make():
    g, h, m = prepare()
    groups = []

    def row(id, cap, prompt, key, **kw):
        return dict(id=id, cap=cap, prompt=prompt, key=key, **kw)

    groups.append(
        [
            row(
                f"G{i}",
                512,
                x["question"]
                + "\nEnd with a final line containing only the numerical answer.",
                x["answer"].split("#### ")[-1],
            )
            for i, x in g
        ]
    )
    groups.append(
        [
            row(
                f"H{i}",
                768,
                "Complete the specified function. Return the entire Python function including required imports, without explanation.\n"
                + x["prompt"],
                dict(test=x["test"], entry=x["entry_point"]),
                reference=x["prompt"] + x["canonical_solution"],
            )
            for i, x in h
        ]
    )
    groups.append(
        [
            row(
                f"M{name}-{i}",
                128,
                x["question"]
                + "\n"
                + "\n".join(f"{a}. {b}" for a, b in zip("ABCD", x["choices"]))
                + "\nAnswer with just the letter A, B, C or D.",
                "ABCD"[x["answer"]],
            )
            for name, i, x in m[::2] + m[1::2]
        ]
    )
    groups.append(
        [
            row(
                f"R{i}",
                128,
                None,
                key,
                target=n,
                doc=corpus(name),
                dummy=[f"K{i}94Z", f"X{i}61Q", f"H{i}38Y"],
            )
            for i, (name, n, key) in enumerate(
                [
                    ("pathlib", 2048, ["X062Q"]),
                    ("zipfile", 8192, ["K194X", "H138V"]),
                    ("shutil", 2048, ["K284Z", "H238T"]),
                    ("tarfile", 8192, ["X361P"]),
                ]
            )
        ]
    )
    weather = tool("weather", "指定都市の天気", city="string")
    stock = tool("stock", "在庫照会", sku="string")
    price = tool("price", "単価照会", sku="string")
    book = tool(
        "reserve",
        "会議室予約。全引数必須",
        room="string",
        hour="integer",
        people="integer",
    )
    cancel = tool("cancel", "会議室予約の取消", room="string", hour="integer")
    tasks = [
        ("金沢の天気を調べて。", [weather], ["weather", {"city": "金沢"}]),
        (
            "会議室Aを14時に3人で予約して。",
            [book],
            ["reserve", dict(room="A", hour=14, people=3)],
        ),
        ("型番AZ-27の単価を調べて。", [stock, price], ["price", dict(sku="AZ-27")]),
        (
            "会議室Bの9時の予約を取り消して。",
            [book, cancel],
            ["cancel", dict(room="B", hour=9)],
        ),
        ("会議室Cを11時に予約して。不足情報は推測せず質問して。", [book], "ask"),
        ("外部情報は不要。7と8の和を数字だけで答えて。", [price, weather], "15"),
    ]
    groups.append(
        [row(f"T{i}", 192, s, key, tools=t) for i, (s, t, key) in enumerate(tasks)]
    )
    groups.append(
        [
            row(
                f"J{i}",
                256,
                "説明やコードフェンスを付けずJSONオブジェクトだけで答えてください。"
                + s,
                key,
            )
            for i, (s, key) in enumerate(
                [
                    (
                        "部署deptの下にnameが開発、idsが整数3,1,4の順の配列となるオブジェクトを置く。",
                        dict(dept=dict(name="開発", ids=[3, 1, 4])),
                    ),
                    (
                        "activeは偽、countは整数0、memoはnull、codeは文字列007。",
                        dict(active=False, count=0, memo=None, code="007"),
                    ),
                    (
                        'textの値は1行目が He said "Hi" で2行目が C:\\tmp 。前後の空白は含めず、行間は改行1つ。',
                        dict(text='He said "Hi"\nC:\\tmp'),
                    ),
                    (
                        "キー「駅」に「東京」、キー「行先」に「新大阪」、キー「種別」に「のぞみ」を設定。",
                        {"駅": "東京", "行先": "新大阪", "種別": "のぞみ"},
                    ),
                ]
            )
        ]
    )
    return [
        [
            q
            for group in groups
            for q in group[half * len(group) // 2 : (half + 1) * len(group) // 2]
        ]
        for half in range(2)
    ]


if __name__ == "__main__":
    bank = make()
    signature = hashlib.sha256(json.dumps(bank, sort_keys=True).encode()).hexdigest()
    assert signature == Path("bank.sha256").read_text().strip()
    Path("data/bank.json").write_text(json.dumps(bank, ensure_ascii=False))
