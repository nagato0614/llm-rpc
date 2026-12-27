# Nano 100Kまでの実測と品質判定

**固定50%のShared先行＋CPU融合で、8Kは3回中央値41.274 tok/s、100Kは1回40.210 tok/s。** 100Kの両区間が40を超えた。長文での再現性と50万入力の達成はこの結果からは判断できない。常用配備は維持した。

## 測定条件

Ryzen 7 3700X、RTX A4000、NemoChonk-Nano-95B-A7B-Preview-MXFP4。trial2、MoEキャッシュ6,656 MiB、ubatch 16、batch 256、8スレッド、CPU固定50%、K/V q8_0、FA有効、1スロット、seed 42、temperature 0。各系列で40入力・128生成のウォームアップ後、同じ入力ID列を毎回新規に処理。全7回で再利用0、切り捨てなし、指定出力数で終了。decodeはprefillを除く。

| 入力 | 出力 | 構成 | 各回のdecode tok/s | 判定 |
|---:|---:|---|---|---|
| 8,192 | 1,024 | trial2固定基準 | 33.217 / 33.741 / 33.901 | 中央値33.741 |
| 8,192 | 1,024 | 併用版 | 41.001 / 41.778 / 41.274 | 中央値41.274、基準比+22.3% |
| 100,000 | 2,048 | 併用版 | 40.210 | 1回、前半40.174 / 後半40.246 |

100Kはprefill 789.066秒、decode 50.908秒、総経過840.073秒。decodeは24.870 ms/token。40 tok/sの目標に対する余裕は約0.13 ms/token。100Kの同条件の固定基準は未測定。過去の別構成の100K実測33.18 tok/sを対照とした場合、構成差を含む。

| 併用版 | decode中のGPU受信 MB/s | VRAM最大 MiB | 最大RSS kB | VmSwap |
|---|---:|---:|---:|---:|
| 8K | 9,312 / 8,472 / 8,702 | 15,721 | 50,706,244 | 0 |
| 100K | 8,171 | 15,713 | 50,725,464 | 0 |

GPU受信はデバイス全体の1秒サンプル平均。100Kは48点。システム全体のpswpout増分は0、pswpinは8Kの3回目に94ページ、100Kに95ページ。プロセスのスワップは観測時0。

## 高速化の内訳と品質

8K入力・512生成の固定列では、CPU先行35.111、GPU補充も先行37.788、Sharedも先行39.393、CPU融合単独33.641、併用39.592 tok/s。固定基準は33.333 / 33.187。併用のGPUのCPU待ちは1.774 / 1.831から0.097 ms/tokenへ短縮。28層×448ステップでCPU担当18,159、GPU補充18,159、ヒット89,122は同一。先行案は計時区間が変わるため、合流時刻の単純差を効果としない。

- CPU融合は担当外の活性化と再量子化を省き、32要素単位で計算。合成入力の全出力は3回ともビット一致。2 Expert担当の中央値は288.75→175.51 µs。
- 固定50%の併用版は同条件の固定基準と256入力128位置、8K入力64位置の全語彙FP32ロジットが一致。8Kは8位置ごとに採取。100KでのTeacher Forcingは未実施。
- 常用条件の対照と6,656 MiB固定基準は品質閾値外。5,120 MiB・ubatch 32に揃えた併用版は常用条件の対照と全保存行が一致した。対照は試験ライブラリで常用設定を再現したもの。
- dynamicは固定列40.261 tok/s、転送75.75 MiB/token。256入力で平均KL 0.006583、P99 0.077312、Top-1 97.66%のため不採用。固定40・55・60・70%も品質閾値外。Q8 2ワープを加えた版も256で不合格。
- 算数、区間マージのコード生成と実行5ケース、2,000件の検索、lookupの引数確認に合格。

## 100Kの診断

別のNsight Systems診断は保存済みKV 99,966トークンを復元し、末尾34トークンを追加。109ステップで28.704 ms/token。GPUのQ8行列ベクトル積12.298、補充6.129、索引0.831 ms/token。CPUグラフとGPUの重なりは5.542 ms/token、CPUグラフ中のGPU空きは0.676 ms/token。各項目に重複があり、診断値は新規入力の速度に含めない。

## 再現手順

Linuxの保存済み試験ディレクトリで実行する。試験用trial2、Releaseオブジェクト、固定ID列、既存の測定スクリプトが必要。100K実測は索引とマスクを追加する前の版。

```sh
cd ~/project/llm/nano-mac-rpc/logs/moe-screen-dec27
python3 ../../src-cache/deployment/scripts/build-nano-overlap.py new-libs
export TRIAL_LIB="$PWD/new-libs:$PWD/trial2"
export NANO_BALANCE_FIXED=1 NANO_SHORTCUT=shared GGML_CPU_NANO_FUSE=1
python3 overlap_runner.py new-speed 6656 16 .5 speed
python3 overlap_long.py new-depth100 6656 16 .5 long 100000 2048
```

実測の記録はLinuxの `overlap-ref`、`overlap-speed`、`overlap-depth100`、`overlap-profile100`。100Kの実入力ID列SHA-256は `89d4a24c150f4aa323e28e22797b7eab333c604efe459cf274a1868219f11a5e`。8Kは `02a9a1a4c036a17607c237719ae4ff071a21267d1b9f30b9b2cb98d33215c7b3`。100KのプロセスマッピングでCPUとlibllamaはoverlap-libs、CUDAはtrial2を確認した。

実装は `f6dff0c69`。全体報告は [NANO-OVERLAP.md](NANO-OVERLAP.md)、設計と試験用差分は [design-study/REPORT.md](design-study/REPORT.md)。
