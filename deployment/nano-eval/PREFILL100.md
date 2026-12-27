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

### 32トークン時の診断

[層別集計](prefill100-host32.json)はBの保存済みオブジェクトにホスト計測を追加した診断用の再リンク版。8,192入力、256 ubatch、28層。CPU担当は0件。ヒット156,071件、補充619,859件、追い出し619,859件。重みは2,071,777,050,624 bytes、241.19 MiB/token。GPUヒット率は20.11%、重複率は66.17%。層4・5・3・8・7・9だけで補充の約35%を占める。16トークン時とはCPU分担も異なる。

L0の独立コピー50件（855,638,016 bytes以上）の帯域中央値は13.90 GB/s。ボード上の実際の非同期転送は未計測。この帯域を仮定した場合、32トークン条件の転送だけで18.20 ms/token。目標の4 msに収まる上限は約53.02 MiB/tokenで、転送量を約78%削減する必要がある。計算と完全に重ねても、同じ帯域で同量の重みを送り続ける限り250 tok/sには届かない。

L0のB自身の再生は不合格。PrefillとDecodeでそれぞれ12件のMoE差、他の演算に25件の差があり、MXFP4両フェーズとPrefill GEMVの単体捕捉が不足。選択した4件のホスト担当演算はCPUでバイト一致し、CUDA再生との差は最大0.000881135。CPUアクセス可能なバッファの所有デバイスを実行先として記録していたため、診断の判定を修正した。単体のGET_ROWSは記録した入力から出力を再現できず、入出力の採取時点を要調査。

L4の連続リクエストは固定ID列を60,000入力で準備し、70・128・512・1,024・1,024・1,197・2,318を追加する。実運用の合計と範囲に合わせた合成条件で、各回の生成は256固定ID。各追加分の再利用数とTTFT、E2Eを記録する。

### 判定と残課題

[候補のL1](prefill100-l1.json)はBの専用再リンク版で `NANO_PREFILL_SHORTCUT=1`、8,192入力、32トークンと1トークンの代表6層を再生した。両フェーズでExpert ID・スロット・層出力・シーケンス状態はバイト一致。層17・22・32のIndexer Top-Kは順序差があり、各行をソートした診断では集合差は0。既存のバイト比較を維持し不合格とした。B自身の16トークン再生にも同じ層の差がある。異なるubatchの層時間から速度差は判定しない。

L0・L1で不合格となったため、L2・L3・L4は未実施。常用配備はBのまま。次の課題はキャッシュ補充後の入力採取を保証し、実行バックエンドを正確に識別してL0を再検証すること。候補の性能比較には、同じ32トークン条件で通常起動時の転送時間、計測負荷、CPU担当可能な境界の検証が必要。ホスト計測の7,168行はLinuxの `~/.local/state/nano-eval/prefill-compare/capture32/host-rows.json` に保存した。

重みの各補充を3,342,336 bytesとすると、同じ実効帯域で4 ms/tokenに収まるのは約16.6件/tokenまで。今回の32トークン条件は75.67件/token。補充上位6層の転送を仮に全て除いても約157 MiB/tokenが残る。局所的なキャッシュ配置だけで目標を達成できる根拠はない。CPU分担の復活と補充量の抑制を先に調べる。
