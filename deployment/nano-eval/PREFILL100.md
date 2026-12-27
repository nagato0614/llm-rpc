# Nano Prefill 100K

性能の対照は常用B（5120 MiB、ubatch 32、q8_0、固定50%、Shortcut shared）。品質の対照はA。Cの100K Cold 126.963 tok/s、Decode 39.940 tok/sは過去の単発測定で、同条件のB対照とは別に扱う。CはAとの品質比較に不合格。Bの8K/1024生成は既存中央値40.663 tok/s。

## 実行

Linuxで稼働中の推論を終了し、GPUとメモリを空ける。Macからは同じスクリプトがSSH経由でLinuxへ渡す。試験中の常用サーバー操作は避ける。ステータスと再開は同じ引数を使う。構成ファイルはLinux側に置く。

```sh
bash deployment/evaluate-nano.sh --mode baseline --profile B --change prefill100
bash deployment/evaluate-nano.sh --mode baseline --profile B --change prefill100 --status
systemctl --user stop nano-evaluate.service
bash deployment/evaluate-nano.sh --mode baseline --profile B --change prefill100 --resume
```

候補は `--mode candidate --config /path/to/variant.json` を指定する。Bの保存済みオブジェクトを専用ディレクトリへ再リンクし、二つの変更箇所を差し替える。通常のBのファイルは書き換えない。候補に追加する設定は次の通り。

```json
{"build":{"relink":{"NANO_PREFILL_SHORTCUT":"1"}}}
```

計測用は `NANO_MOE_HOST_PROFILE` のみを1にする。空の `relink` は再リンク自体の差を確認する対照。計測用の速度は計測負荷の算定に使う。試験後はLinuxで `bash ~/project/llm/start-nano-fast.sh --profile stable` を実行し、`--status` とヘルスチェックで確認する。

## 経路

```mermaid
flowchart LR
    I[層入力] --> A[MQA・Indexer または GDP]
    I --> R[Shortcut Router・Top-K]
    A --> S[Shared FFN]
    R --> P[Expert選択と補充計画]
    P --> U[重み転送]
    U --> M[GPU行列演算]
    P --> C[対象のCPU演算]
    M --> J[結果統合]
    C --> J
    S --> J
```

```mermaid
sequenceDiagram
    participant G as グラフ
    participant C as キャッシュ
    participant D as GPU
    alt Bの複数トークン
        G->>D: Attention・Shared FFNに必要な入力
        G->>C: Shortcutの選択ID
        C->>D: 補充・slot map
        G->>D: Expert演算・統合
    else 候補の複数トークン
        G->>C: Shortcutの選択IDを先行
        G->>D: Attention・Shared FFNを展開
        C->>D: 補充・slot map
        G->>D: Expert演算・統合
    end
```

候補の図はグラフ構築順を示す。転送と演算の実時間の重複は未検証。ホスト経路ではIDの読み戻し後に同期し、同一Expertの重複を除く。連続するExpertとスロットは一括転送する。GPU内検索は最大8トークン。CUDAの既定オフロード境界は32で、ホスト側のCPU分担が使えない場合がある。1トークン時は従来の経路を維持する。

## 計測

`analysis.py moe-host server.log` で層別・ubatch別のJSONを得る。clockは物理層の累積トークン位置。再利用距離は前回の選択ubatchの開始位置との差。hits、fills、cpu_expertsはユニーク数、cpu_pairsとgpu_pairsはトークンとExpertの組数。weight_bytesは補充する重みとスケールの合計。read_wait_usはID読み戻しと先行処理の待機を含む。submit_usは投入までの時間で、DMA完了時刻は含まない。ウォームアップ、履歴構築、測定区間を区別し、待機とGPU実行時間は重ねて加算しない。

L2は8,192・60,000履歴に512・2,048入力を追加する。L4は128追加と合計100,000の条件、Cold 512・2,048・8,192・100,000を加える。復元は計測前に行い、実際の再利用数を検査する。Decodeは先頭出力を除く2,048区間。L2でノイズを超える改善がない場合は停止。品質閾値は既存の設定を維持する。

Bの8,192入力を16トークンずつ実行したL0の入力記録では、選択2,293,760組、重複除去後1,035,414件、ヒット464,480件、CPU担当285,461件、補充285,473件。重み909,945.19 MiBは111.08 MiB/tokenに当たる。250 tok/sには27.12 GiB/sが必要。PCIe 4.0 x16で符号化後の上限を約29.34 GiB/sとすると、転送だけで約3.70 ms/token。これは理想値で、実効帯域と重畳率は別途測る。32トークンの通常運用へ直接外挿しない。
