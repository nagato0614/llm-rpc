# Nano 実機ベースライン

2026-12-27開始。基準ソースは main e5aa99109、比較起点 nano-rpc-base。実機の再測定は進行中。今回の8K最高中央値を暫定の研究用として配備した。現行の採用判定は A を維持。

## 実装と実測履歴

Ryzen 7 3700X、RTX A4000 16GB、約63 GiB、NemoChonk-Nano-95B-A7B-Preview-MXFP4、画像投影はCPU、KV q8_0、FA on、534528、1 slot、batch 256、8 threads、seed 42、temperature 0。モデルロード後に40入力128生成でウォームアップ。過去の8Kは新規入力8192、1024生成、再利用0。入力IDのSHA-256は 02a9a1a4c036a17607c237719ae4ff071a21267d1b9f30b9b2cb98d33215c7b3。100Kは 89d4a24c150f4aa323e28e22797b7eab333c604efe459cf274a1868219f11a5e。

|構成|実行環境|過去の観測|
|---|---|---|
|A|fast-runtime/bin、5120 MiB、ubatch 32、固定50%|常用版の8K中央値32.975 tok/s|
|B|Cのライブラリ、5120 MiB、ubatch 32|試験用常用条件対照との保存行一致|
|C|overlap-libs → trial2 → fast-runtime/bin、6656 MiB、ubatch 16|8K 41.001 / 41.778 / 41.274、100K 40.210 tok/s 1回|
|D|overlap-mask → overlap-libs → overlap-score → fast-runtime/bin、6656 MiB、ubatch 16|250K 38.691 tok/s 1回、8K固定列39.674 tok/s 1回|

B～Dは NANO_BALANCE_FIXED=1、NANO_SHORTCUT=shared、GGML_CPU_NANO_FUSE=1。無効にする場合は変数を削除する。trial2のCUDAは動的調整を持つため固定フラグが必須。CではlibllamaとCPUをoverlap-libs、CUDAをtrial2から取得する。Dではlibllamaをoverlap-mask、CUDAをoverlap-scoreから取得する。過去のr1-mapsで確認した。個別のSHA-256は nano-profiles.json に格納。共通のサーバーと依存ライブラリは fast-runtime 由来。サーバーの表示は build 13576、aa8f990f1、GNU 11.4.0。保存済みfork-bound-srcはこのコミットにFA変更3ファイルを加え、3e303fd951の各ファイルと一致。GGMLはcf11ccf42。f6dff0c69にtrial2、mask、scoreを適用した4ソースのSHA-256は保存済み実験ソースと一致した。

- [DECODE-PERFORMANCE](DECODE-PERFORMANCE.md) c00e838ef。dioはモデル読込時に直接I/Oを使い、46,512 MiBの重みをCUDA_Hostへ置く。FAは全KVを保持しながら選択上限2048を伝え、既存の疎なカーネルを選択。100Kで32.33 tok/s、従来比25.8%改善。選択行の直接参照は32.22。
- [MOE-DECODE-SCREEN](MOE-DECODE-SCREEN.md) 共有CRFの半減期128。ミスの低CRF側をCPUへ回す。固定50%はミスに対する割合。容量変更とubatch変更を分けて判定する。6912 MiBではCUDA Graph確保に失敗。
- [設計調査](design-study/REPORT.md) 3e303fd951。trial2はGPU側の割当と計時を変更。CPU先行、補充先行、Shared先行は依存が解けた時点で処理を開始し、合流前の待機を減らす。f6dff0c69でShortcut MoEとCPU融合を導入。融合は担当行のみ活性化と32要素単位の再量子化をまとめる。
- [NANO-100K](NANO-100K.md) 09b0e3bed。固定列8Kで基準33.333 / 33.187、CPU先行35.111、補充先行37.788、Shared先行39.393、融合のみ33.641、併用39.592。GPUのCPU待ちは約1.8から0.097 ms/tokenへ低下。融合の2 Expert単体は288.75から175.51 µs。固定列と自然生成は別系列。
- [NANO-OVERLAP](NANO-OVERLAP.md) 646f0c924。DはQ8_0の4ヘッドをまとめて採点し、単一クエリ・単一系列・連続KVのときにマスクを簡略化。索引スコアと選択ID、マスク108条件で一致。長文での品質は再確認が必要。
- [ZEN2-DECODE](ZEN2-DECODE.md) 4行同時計算とプリフェッチは8スレッドで改善なし。部分再配置は全ミスで低速、損益分岐は約81～87%、加算順も変化。dynamicは平均KL 0.006583、P99 0.077312、Top1 97.66%。Q8 2ワープも品質不合格。再採用しない。
- [DECODE-40](DECODE-40.md) 旧combinedの500Kは28.37 tok/s。Dの旧500K試験は16,384入力で中断。今回の新規500K、16K・32K正式評価は保留。

## 今回の測定

[機械可読の集計](nano-eval/baseline-results.json) の historical は過去の実測、stage1 は今回の実測、diagnostics は過去の診断。Aは32.594、32.050、33.000 tok/s。中央値32.594、30.68 ms/token。観測範囲0.950 tok/s、中央値比2.91%。同じ条件での暫定検出幅はこの範囲を使う。異なる構成間では双方の範囲の大きい方を使う。3回の範囲から統計的な信頼区間は求めていない。

Bは40.409、40.663、41.106 tok/s。中央値40.663、24.59 ms/token。A比+24.75%、差8.069 tok/sは両系列の観測幅を超えた。BのPrefill中央値は81.859 tok/s。AとBは各対応回の生成テキストSHA-256がすべて一致した。両構成とも履歴の異なる3回の出力は異なる。Teacher Forcingの判定は保留。Bの2回目のDecode中はSMクロック中央値1605 MHz、最大85℃、GPU使用率平均95.9%、GPU受信平均11,336 MB/s。取得を途中で始めたため先行分は欠測。perf_event_paranoid=4でIPC、L3ミスは取得不可。GPUメモリ利用率は帯域の直接測定値ではない。

Cは41.339、41.724、41.358 tok/s。中央値41.358、過去比+0.20%。Prefill中央値128.604 tok/s。Dは41.256、41.832、41.430 tok/s。中央値41.430。DとCの中央値差0.072 tok/sは観測範囲0.575 tok/sより小さいため、長文版の速度優位は未確定。C・DはAとの生成テキスト一致が各0/3。C・Dの8K試験ではVRAMが約15,700 MiBの表示値に達した。温度・クロックはJSONに記録。実行順はA、B、C、Dで各3回連続。交互測定による再確認が必要。

Aの新試験基盤による256入力・512生成はE2E 18.732秒、TTFT 3.363秒、Decode 33.249 tok/s、Prefill 76.840 tok/s。15秒との差は+3.732秒。SSE通知間隔のP50 / P95 / P99 / 最大は29.880 / 34.017 / 36.394 / 42.015 ms。モデルロード63.850秒は除外。1回の暫定値。直後の18080再利用でEADDRINUSEとなり、待受が終了したことを確認。事前bindにSO_REUSEADDRを追加し、完了済みの結果を再利用して品質試験から再開した。

Bの256/512はE2E 15.630秒、TTFT 3.362秒、Decode 41.656 tok/s。目標との差は+0.630秒。Aと出力ID列が一致。SSE通知間隔のP50 / P95 / P99 / 最大は23.583 / 26.075 / 28.484 / 136.977 ms。通知間隔は内部の停止時間と区別する。

Aの再起動間は256/128位置と8K/65位置で全語彙262144のFP32ロジットがビット一致。過去のBの保存列を今回のAに照合した256入力は平均KL 0.003822、P99 0.027541、Top1 98.4375%、平均NLL差+0.00676。差は0位置から発生し、Top1が異なるのは55、76。過去のBは8Kを先に処理しており、今回のAは256を先に処理した。履歴が異なる比較を採用判定から除く。historyモードは8K→256の順を再現して比較する。

Bの新規2プロセスは同じ履歴のAと256で128位置、8Kで65位置すべてビット一致。Bの自己比較とA比較は平均KL、P99、NLL差が0、Top1 100%。Bは短文の品質合格候補。逆順の履歴と100Kの結果がそろうまでstableはA。

CとDは再起動間で全保存位置のロジットがビット一致。両構成の初回同士も同一。Aとの比較は下表のとおりで、どちらも品質閾値外。初回生成位置から差がある。BとCでは容量・ubatchが異なるため、B16とC32を追加して原因を分離する。

|入力|平均KL|P99 KL|Top1|平均NLL差|
|---|---:|---:|---:|---:|
|256|0.008198|0.076006|96.094%|+0.038751|
|8192|0.002008|0.041087|98.462%|−0.005177|

CとDの256/512は14.571秒と14.479秒。Decodeは42.635と42.970 tok/s。両構成の生成IDハッシュは一致。15秒目標との差は−0.429秒と−0.521秒。各1回の暫定値。

## 容量とubatch

固定50%、Shared先行、CPU融合を共通とし、プロセスを起動し直して比較。全構成の自己比較は全保存位置でビット一致。Aに対する256と8Kの値を示す。

|容量 MiB / ubatch|256 平均KL / P99 / Top1 / NLL差|8K 平均KL / P99 / Top1 / NLL差|
|---|---|---|
|5120 / 32 B|0 / 0 / 100% / 0|0 / 0 / 100% / 0|
|5120 / 16 B16|0.007927 / 0.075871 / 97.656% / +0.015458|0.000686 / 0.015258 / 100% / −0.011199|
|6656 / 32 C32|0.006030 / 0.066919 / 96.875% / +0.013726|0.000756 / 0.013139 / 100% / −0.006665|
|6656 / 16 C|0.008198 / 0.076006 / 96.094% / +0.038751|0.002008 / 0.041087 / 98.462% / −0.005177|

容量固定でubatchを変えた場合とubatch固定で容量を変えた場合に、いずれも256と8Kで閾値外。両方を変えると8Kの平均KLが個別変更の和を超えた。最初の差は位置0で、生成履歴の分岐以前に発生。原因層や演算の特定は保留。次の診断では同一入力で最終Prefillの層出力、Router ID、CPU/GPU担当を照合する。

## 短縮試験と計測負荷

8Kでは先頭8158トークンのKVを保存し、各回の復元後に34トークンを新規処理。3回とも再利用8158、再計算0。Cの短縮中央値41.581 tok/s、通常との差+0.54%。Dは41.728 tok/s、差+0.72%。順位逆転0。両構成で対応回の生成IDハッシュは一致し、同一構成内の3回は異なる。入力履歴全体の復元は未確認。通常測定は1024/秒、短縮測定は1023/秒で計算するため、定義差は約0.10%。2構成・8Kだけの校正結果であり、逆転がないことを他の長さに外挿しない。

Cの復元時間中央値103.375 ms、Warm TTFT中央値0.486秒。Dは102.016 ms、0.487秒。復元時間はTTFTに含めない。Cの診断フックは40.745 tok/s、通常中央値との差−1.48%。1回の診断でサンプル間隔のP50 / P95 / P99 / 最大は24.137 / 26.656 / 31.344 / 144.592 ms。フックによる実行時間の総和0.543秒には通常Samplingも含む。

Dの計測フックは41.025 tok/s、通常中央値との差−0.98%。Sampling間隔のP50 / P95 / P99 / 最大は24.043 / 26.238 / 28.435 / 144.036 ms。フック内の時間総和は0.498秒。CとDの診断は各1回のため、差に測定ノイズが含まれる。

## 100K 新規入力

Cの初回は100000入力・2048生成、再利用0。Prefill 787.633秒、126.963 tok/s。目標400秒との差は+387.633秒。TTFT 787.690秒、Decode 51.252秒、39.940 tok/s、25.037 ms/token。25 msとの差は+0.037 ms。1024生成ごとの速度は39.800と40.081 tok/s。過去の計算方式に換算すると39.960 tok/s、過去の40.210との差は−0.62%。E2E 838.949秒の93.88%をPrefillが占める。100K/16384の目標に対しては生成数が違うため比較を保留。現行のPrefillとDecode速度を一定と仮定した単純推定では約1198秒、目標840秒に対し約358秒超過。正式なE2Eは未測定。

## 起動・復旧

Macの start-codex-nano.sh は既定 stable、明示 --profile fastest または --profile legacy、--list-profiles、--status、--list-models、--check、--fans、-C を受け付ける。Codex自身の --profile は -C の後に置く。fastest は暫定D。実Aとの品質比較で閾値外。stable と legacy は A。Linuxは systemd-run で nano-fast.service を作成。MacセッションごとにSSHで共有ロックを保持し、別のSSHトンネルを127.0.0.1へ張る。切替時は排他ロック、接続、スロット、測定ジョブを確認する。終了後に再実行する。

Linuxの ~/project/llm に nano-profiles.py、nano-profiles.json、scripts/start-nano-fast.sh を配備する。python3 nano-profiles.py install C は保存済み実測ライブラリをハッシュ照合して nano-mac-rpc/profiles/C に配置する。B、Dも同様。起動時に試験ディレクトリは不要。既存の fast-runtime、linux-baseline.sh、モデルを使用する。既存配備を上書きせず、新しいハッシュは再測定後に登録する。旧スクリプトは start-nano-fast.legacy-27.sh に退避。停止後に旧ファイルを復元できる。

ソースからの再構築は Linux の checkout で以下を実行する。新規出力のハッシュと実測結果は別管理する。過去のリンクは既存オブジェクトを混合したため、全体の同一性は未確認。

```sh
export NANO_CMAKE="$HOME/project/llm/.tools/cmake-3.31.8-linux-x86_64/bin/cmake"
bash deployment/scripts/rebuild-nano-profile.sh C "$HOME/project/llm/nano-mac-rpc/rebuild-C"
bash deployment/scripts/rebuild-nano-profile.sh D "$HOME/project/llm/nano-mac-rpc/rebuild-D"
```

Macの実行環境でスクリプト経由のSSH接続は Operation not permitted。Linux側の一覧、停止状態表示、測定中の起動拒否とハッシュ検証を確認。MacのCodex連携、実サーバー切替、画像、ツールは未検証。

## 評価

Linuxの nano-mac-rpc/baseline-27 に試験専用コード、hook.so、probe、結果を保存。実行中は nano-baseline-stage1 と nano-baseline-stage2 の状態を systemctl --user status で確認する。第1段階は過去の overlap_runner.py を再利用。第2段階は nano-eval の client.py と baseline.py を利用する。単体試験12件はPython 3.10で合格。L0のキャプチャと再生は未検証、L1の状態付き層再生の実装と検証は [評価基盤の手順](nano-eval/EVALUATION.md) を参照。

```sh
cd ~/project/llm/nano-mac-rpc/baseline-27
python3 deployment/nano-eval/report-baseline.py "$PWD"
bash deployment/nano-eval/run-baseline.sh "$PWD" quality
bash deployment/nano-eval/run-baseline.sh "$PWD" calibration
bash deployment/nano-eval/run-baseline.sh "$PWD" long
```

選定後に selected、long-quality、full に構成名を付けて実行する。完全版は16K成功後に1回。固定列は合成ログと過去の応答長を用いる。通常速度はフックなし、診断は別プロセス。旧系列の速度は生成数/秒、新系列は初回サンプルを除いた生成数/秒。比較時に定義をそろえる。256入力は128位置、8192入力は512生成の65位置。平均KL≤0.001、P99≤0.01、Top1≥99%、平均NLL差≤0.01。各構成の自己比較とA比較を分ける。KV保存はGDPとIndexerを含む。CRF・MoE・dynamic状態の復元は未確認。短縮試験は最大誤差3%以内、明確な順位逆転なしを確認する。

## 過去の診断と次の課題

100KのCは24.87 ms/token、250KのDは25.85 ms/token。25 msとの差はそれぞれ−0.13、+0.85 ms。Prefillは789.066秒と2100.255秒、250 tok/s目標との差は+389.066秒と+1100.255秒。100Kおよび250Kの診断は保存KVと34追加の別条件。GPU区間の重複を含む集計は足さない。250KではCPUマスク中のGPU空き0.749、索引スコアのみ1.129、GPU補充全体6.591 ms/token。単独区間を完全に除去する理論上限と実装で得られる時間は異なる。まずPrefill、次に長文の索引・マスクとGPU補充の非重複区間を測る。500Kの目標差と固定列100000生成の差は未測定。

```mermaid
sequenceDiagram
    participant Host as CPU
    participant GPU as CUDA
    Host->>GPU: Routerとキャッシュ照合
    GPU-->>Host: ミスの担当を確定
    par CPU担当
        Host->>Host: Expertと活性化・再量子化
    and GPU担当
        GPU->>GPU: 補充とヒットの処理
        GPU->>GPU: SharedとAttention
    end
    Host-->>GPU: CPU結果を転送
    GPU->>GPU: 合流と出力
```

次回のCodex向け指示。実測済みの構成、入力ID、ロード先、初期履歴を固定し、短縮試験の誤差判定後にABBAで差を確認する。PrefillとDecodeを分け、待ちを含む非重複時間を最初に特定する。品質閾値を維持し、改善幅が測定ノイズを超えた候補のみ長文へ進める。
