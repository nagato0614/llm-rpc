# 再集計と再開

対象は 96bb498234c63d40abbe780d08d55a24cc4e6f16。Linuxで保存した long-lw-292233-l2 を読む。以下で `src` はこのディレクトリのコピー。Python 3.10以上、g++、元のLinuxホストが必要。図のみmatplotlibを使用する。最初に既存の s0-repro-96 と起動中プロセスを確認し、同時実行しない。公開するのはコード、文書、集計表、図に限定した。

## 既存証跡の再集計

Linuxの `~/project/llm/nano-mac-rpc/s0-repro-96` に今回の `raw/`、`*.result`、`offline.json`、`pieces.json` がある。まずこちらを使う。新たな推論は不要。

```sh
cd ~/project/llm/nano-mac-rpc/s0-repro-96
python3 trace.py
python3 audit.py
python3 vocab.py
python3 export.py . tables
```

Macでは成果物の元データを `~/project/llm/l2-analysis-data` に保管。以下はこのソースディレクトリで行う。

```sh
data="$HOME/project/llm/l2-analysis-data"
python3 -m unittest -v test_rows
python3 export.py "$data" results
python3 graph.py "$data" results
```

`positions.jsonl` はdata側に生成する。各行は判定名mode、0始まりのposと以下の値を持つ。

|キー|定義|
|---|---|
|s10, c10|Sと比較側の降順10件。各要素はID、FP32 logit、FP64確率、文字列。GGUFのGPT系バイト表現を戻し、単独でUTF-8にならないバイトはエスケープ。元の綴りはpieces.json|
|id, ps, pc, dp|確定ID、S確率、比較側確率、比較側−S|
|s1, c1, margin, pgap|両者の1位ID、Sの1位−2位のlogit差と確率差|
|rank, ps_c, needed, shift, flip|比較側1位のSでの順位と確率、同点までの必要相対変化、実変化、逆転の有無|
|kl, js, tv, hs, hc, nll|KL(S‖C)、等重みJS、全変動距離、Sと比較側のエントロピー、log pS(id)−log pC(id)。自然対数|
|max_abs, offset, centered_rms|絶対誤差最大、全語彙の差C−Sの平均、平均を引いた差の二乗平均平方根|
|top5, equal|Sの1位より高い比較側logitが5個未満なら1、FP32の4バイトが同一の語彙数|
|binary_kl, dc_s1|確定IDと残りの二値KL（確率が0か1なら省略）、Sの1位の確率変化（比較側10位圏外はnull）|

rows.cppは各行の最大を引いて指数とlog確率をFP64で計算する。順位の同値は高い値の個数＋1、表示順は同点時にID昇順。PPL比はexp(平均NLL差)。bit_equalは全位置と全語彙で一致したFP32値の割合。比較表のshare1、share5、flip_shareはKL総和に対する最大行、上位5行、逆転行の割合。総和0の寄与率は未定義。trace.json内の区間は開始を含み終了を含まない。batchesは開始、終了、論理上限、ubatch上限。edgesは開始、終了、確定済み数、観測フックの分岐番号。routesのfirstは層・位置・順位、Sと比較側のExpert・CPUフラグ・スロット。statesは4096バイトページのFNV-1aハッシュの相違数、完全ページ数、初出番号。equalは端数含む全ページのハッシュ列比較。ハッシュ差は誤差の大きさを示さない。

## 初回構築の記録

下記は実験の来歴。完了済み条件を別ディレクトリで再取得しない。解析を再構築する場合は専用の兄弟ディレクトリにこのソースと親のL2-quality.json、L2-REFERENCE.mdを置く。元データや配備先に書き込まない。

```sh
python3 prepare.py
sha256sum -c ../long-lw-292233-l2/hashes > preflight
python3 analyze.py
python3 vocab.py
```

初回はrows.cppを単独コンパイルし、同じ比較コマンドで31件を順次rawへ保存してからanalyze.pyで照合した。analyze.pyは既存のraw行を利用し、欠測だけをFP32から計算する。S0は2長とも保存時の入力ID・確定ID・全ロジットを照合。既存31件のロジットSHAと入力・確定IDを照合し、主要指標と不一致位置も照合する。prepare.pyは保存済みobserve.cppとroutes.cppから診断用ライブラリを作る。後者は処理境界の記録だけを追加。Linux src-cache のヘッダを使い、実行時ライブラリは正式Fを使う。

## 今回実行したグループ

初回の計測順を以下に示す。通常の再集計では実行しない。既に完了したグループは同じ保存先でスキップする。各起動はロック、既存サーバー、GPU空き、正式配備の照合を確認し、試験専用プロセスだけを終了する。最初のグループだけは固定の専用ポート19674を使用。終了後のTIME_WAITで次の起動前チェックが止まったため、以降は空きポートを選んだ。

```sh
python3 -u stable.py repeat D0 R3 R4 R5 R7
python3 -u stable.py R5b R5c R7b R7c
python3 -u stable.py independent
python3 trace.py
python3 audit.py
python3 vocab.py
python3 export.py . tables
```

- repeat はobserveで R1a、R2b、R2c、R6。D0は担当記録を有効にして D0、R2d、R2e、R6b、R6c。R6cだけは直前もWarm。同一接頭辞の実際の再利用数はcache_nを参照。
- R3、R4、R5はバッチ上限のみを128、64、32に変更。各入力は1回の整数ID列で渡す。R7は保存済み8192入力の1024以上1280未満を先行処理し、API上限1で終了。評価入力はcache_prompt=falseの256 ID。先行処理には本体とDraftの状態変化も伴い、MoE以外のプロセス履歴は厳密に固定できない。
- R5・R7は差が出たため別起動で各2回確認。接尾辞bはobserve、cは担当記録あり。independentはS0と同じ順序で256、8192を処理し、続けて同じ8192をWarmで1回だけ処理。256はR1の最後の独立起動を兼ねる。
- 途中終了時はプロセス、ロック、個別の.result、raw、ログを照合する。集計はrawから再開できる。グループ途中でプロセスが消えた場合、同じキャッシュ履歴は復元できないため、途中までの実測を上書きしたり、独立起動の値を反復の代わりに使ったりしない。既存のログも排他作成で保護する。追加の全語彙行列は照合後に専用一時ディレクトリから除去し、SHAと位置別統計を残した。
