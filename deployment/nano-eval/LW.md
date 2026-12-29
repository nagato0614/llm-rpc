# Nano 95B MXFP4 の Layerwise Prefill 試験

2026-12-29、専用実行 long-lw-291524。**採用なし。** 256入力の本体全語彙比較で両候補が不合格になった。短文と長文の境界は決められない。閾値を下げたり、長文の速度に品質違反の試行を混ぜたりしていない。常用配備はFSM1のまま。

## 適用範囲

[PR #33946](https://github.com/ggml-org/llama.cpp/pull/33946) は12月19日クローズ、未マージ。base 90a6562cd4bdf1b920af4e129f37ca3ef0347684、先頭 0e1a332c6eaaa8836446e3686db227ba36fbbfbd のホストMoE・rewind、次の17be410718bee916c3f2a2e093c611c58802c8b0 のHC・Hybrid Indexer、[末尾904728e0](https://github.com/ggml-org/llama.cpp/commit/904728e090ecec1e3a9494a16a9c57de1738577b) の未使用入力をviewにしてマスク拡大を割当器に認識させる修正を参照。元の対象はQwen35MoEとQwen4Expで、Nanoのビルダーは含まれない。コメントでは#33473が選ばれ、backendのバッファ上限も指摘された。PR自体にもメモリ見積り漏れ、途中失敗時の一部しか戻さない問題がある。

実験起点はfork de5034751。nano-rpc-base (cf11ccf42) との差はCPU・MoE・Nanoの3ファイルで224行追加22行削除。Mac cce2c87f1、Linux d30aa904c の分岐と未コミット変更を取り込まず、独立コピーを使用。実体は aa8f990f1 build 13576、GNU 11.4.0 の保存オブジェクト、overlap-libs の B、layer_build.prefill_sources、fiddler_build.inject、profiles/F の CPU・CUDA (trial2) と表。変更した共有ライブラリは libllama と libllama-server-impl。実験パッチはこの構成専用。他のモデルへの適用、一般ビルドへの組込みは未検証。

start-codex-nano.sh から start-nano-fast.sh、nano-profiles.py resolve stable、FSM1、linux-baseline.sh の順に追跡。RTX A4000 16376 MiB、Ryzen 7 3700X、RAM 62.74 GiB。ctx 534528、1スロット、FA、KV K/V q8_0、8スレッド、dio、batch 256、ubatch 32、MoE 5120 MiB、固定0.5、no-repack、常用のmmprojはCPU。NANO_BALANCE_FIXED=1、NANO_SHORTCUT=shared、GGML_CPU_NANO_FUSE=1、NANO_PREFILL_SHORTCUT=1、GGML_OP_OFFLOAD_MIN_BATCH=33、NANO_FID_TABLE=profiles/F/table。全試験でdraft-mtp、最大1候補、Q3Kout-Q2Kexp、Draft KV q8_0、-ngld 99 -td 8 -cmoed -otd token_embd.*=CPU。APIはLinux 127.0.0.1:19426、毎回専用空キャッシュ。最初のS診断のみimport時のポート変更をLinux内の19371から中継して解消。速度測定への流用なし。

## 容量と移植内容

GGUFの28 MoE層は3–5、7–10、12–15、17–20、22–25、27–30、32–34、36–37（0始まり）。各層のup/downは各855638016 byte、512 Expert、1件3.1875 MiB、全層計45696 MiB。以前のMTP-1ピーク15549 MiBを既設キャッシュ・KV・重み・CUDA Graph・作業領域込みの観測基準に置いた。これらの内訳や今回の厳密な上限は不明。FP32のHCは3072×3×4 byte/ID、W=256で9 MiB、8192で288 MiB。W=256でPRの2面なら18822 MiB、単面でも17190 MiBの試算になり、追加の作業領域なしでも収まらない。13.90 GB/sで全Expertを1回送るだけで約3.45秒。これは全量転送の試算で、選択転送の下限ではない。

そこで既存キャッシュの割当・転送待ちを使い、選択されたExpertを順次格納。容量は変更せず、各ubatch後に同期してFP32残差をホストに保存し次の層へ戻す。転送と演算の同時実行を最大化するPRの先読み2面とは異なる。W=220でホスト残差7.73 MiB、39境界の往復は約603 MiB。PR単体の速度は測定していない。

lw-server.patch は再評価調整後の要求ID数から n_prompt_cached を引き、分割前に選択。NANO_LW_THRESHOLD 未指定で強制、指定時は N ≥ N* で有効。1 ubatch以下を除外。LW用の上限は専用プロセスの -b、通常の要求充填は256まで。lw.patch で層グループ幅を1層とし40パス実行。KV長・再帰セル・Indexerのプール配置を初回のubatchごとに保存し、残り39パスで復元。最終パスだけ元のMTP特徴・logits取得を通す。失敗時は対象系列全体を削除し、既存接頭辞があれば退避した系列を戻す設計。実機での中断復旧は未検証。Decodeや末尾の1 ubatchは通常経路を使用。

## 品質判定

同一入力とSの確定ID列を強制し、本体の各位置262144語彙を比較。温度0、seed 42。Sの確定IDは前回の256と8192の両方に一致。Sの診断は256入力128位置で78提案49採択、8192入力256位置で167提案87採択。N=256のサーバー側チェックポイントで220、32、4に分かれ、LWが動いたのは最初の220（32×6＋28）だけ。末尾にもMTP-1を維持した。比較用の診断時間にはログ・同期が含まれる。

|256入力、128位置|平均KL|P99 KL|Top1|Top5|平均NLL差|PPL比|最大logit差|判定|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|同一ビルドでLW無効|0|0|100%|100%|0|1|0|合格|
|LW、選択ExpertをGPUへ|0.002052|0.015206|99.22%|100%|−0.004513|0.995497|1.88933|平均・P99違反|
|LW、Fiddler維持|0.002004|0.015260|98.44%|100%|−0.003131|0.996874|2.51346|平均・P99・Top1違反|

平均KL≦0.001、P99≦0.01、Top1≧99%、絶対平均NLL差≦0.01を同時に求めた。両候補とも79提案48採択31棄却。診断のPrefillは順に105.14と81.61 tok/s、Decodeは44.38と45.74 tok/s。いずれも速度試験には計上しない。5秒間隔で見たVRAMの最大値はGPU版14963 MiB、Fiddler維持14995 MiBで、瞬間ピークは不明。Cold速度試験のSでは新規5件のPrefill最大15445 MiB。

### 最初の差

GPU候補は先頭ubatchで層0〜2のHC、層3の選択順・Sharedが一致した。層3のCPU担当が87件から0件に変わり、Routedは加算の前から異なる。加算式は nemochonk.cpp の shared + latent_up(routed) のまま。加算結果とHCも不一致。追加の診断を有効にしてもGPU候補の全語彙出力は初回とバイト一致した。

|先頭220 IDの28層合算|GPUヒット|補充|CPU|補充MiB/ID|
|---|---:|---:|---:|---:|
|通常順|6509|907|15107|13.14|
|LW GPU|16370|6158|0|89.22|
|LW Fiddler|7200|901|14420|13.05|

同じExpertのubatch内重複を除いた件数。補充はExpert単位で、個々のDMA呼び出し数とは異なる。実際の経路が変わると後段の選択も変わり、件数の合計は一定にならない。GPU候補はホストで処理していた低頻度Expertも転送するため、W=220では転送量が増加。Fiddler維持時の転送削減は約0.66%に留まる。これを長文に外挿しない。

Fiddler維持時は先頭32 IDの配置・Routed・加算結果・HCが一致。位置32からの32 IDでSはヒット48、補充4、CPU119、LWは91、2、78だった。先頭220 IDの7区間で2候補とも層0〜2のHC、層3のExpert選択順、Sharedはすべて一致。Fiddler維持でも2区間目以降の6区間でRouted・加算結果・HCが異なった。診断オンとオフの全語彙出力はこの候補でもバイト一致。MTPTRACEのremove失敗は各候補0/235、対照0/232。これは連続要求や異常中断からの全状態復旧試験ではない。

**原因の解釈。** 通常順では次のubatchの層3までに他の層が同じキャッシュを更新する。LWでは層3が連続する。Fiddlerはミスだけを選別するため、同じ表、同じ選択列でもCPU/GPU配置が変わる。Sの配置を常に再現するには、LWがまだ計算していない先行ubatchの後段層の選択まで必要になる。事前にSを実行して配置を採取すると最初からSの時間がかかる。今回はこの方法を速度候補にしなかった。最初の相違は配置と同時に現れるが、どの演算カーネルの丸めが支配的かは未確定。Wを広げても既に最初の2 ubatchで生じた配置差を取り消せない。全LW方式の不可能性を示したものではない。

## 保存Sの照合

[LW-inventory.csv](LW-inventory.csv) は追加測定前の各条件の必要数・有効数・不足数。未到達の上位条件も含む。逆転があれば追加する反復は含まない。履歴はColdで空、実cache_n=0。各回空のプロセスと専用ディスクキャッシュ、固定入力のID位置32〜95を64入力8生成してから本測定。N=32は512用列の先頭32 IDを使用し、ウォームアップも同じ512用列を使用。温度0、seed 42、ignore_eos。入力はテンプレートの再適用なしで/tokenize済みIDを直接投入した。TTFTは送信開始から最初のIDを含むイベントまで、E2Eはストリーム完了まで。Decodeは初回を除く。起動とウォームアップは除外。

- [PP250](PP250.md) から512/256を3件。13ファイルのSHA256と環境記録が一致。H01は前回の64・128行集約で品質違反、H02はCPU負荷診断、H03はAVX2の併用を含むため候補行を除外。
- [MTP-FS](MTP-FS.md) のdepth=1、固定2048/512を1件と8192/512を3件。FIDDLER.jsonの実行ファイル、libllama、ggml CPU/CUDA/base、Draft SHA、表、FS環境、共通の測定関数と入力ハッシュを照合。旧プロセス上限32768と現行128000の差は各リクエストの明示512に影響せず、同一条件と扱った。旧プロセスの全マッピングとウォームアップ後の全キャッシュ内容の一致は未確認。512はPP250を優先。
- [FIDDLER](FIDDLER.md)・[SHORTCUT-CD](SHORTCUT-CD.md)の旧速度はMTP条件が違う。Nano-Longの旧BはFS＋MTP-1だが自然生成の総計で、同じID・履歴・生成長を証明できない。いずれも比較表から除外。

## Coldの実測

|N|回数|Prefill|Decode|TTFT|E2E|
|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 72.18 | 53.49 | 0.49 | 5.25 |
| 128 | 1 | 78.22 | 45.40 | 1.68 | 7.30 |
| 256 | 1 | 82.52 | 46.84 | 3.15 | 8.59 |
| 512 | 3 | 88.09 | 47.01 | 5.85 | 11.28 |
| 1024 | 1 | 91.66 | 46.11 | 11.22 | 16.75 |
| 2048 | 1 | 92.86 | 46.25 | 22.10 | 33.15 |
| 4096 | 1 | 94.46 | 46.31 | 43.41 | 48.92 |
| 8192 | 3 | 96.70 | 55.11 | 84.76 | 94.03 |

![Sの入力長別速度とTTFT](LW.svg)

速度の単位はtok/s、TTFTとE2Eは秒。512と8192は列ごとの中央値。SではWの集約なし。512のPrefill範囲は83.42〜97.87、8192は96.09〜99.19。150・200・250はSでいずれも未達。品質を満たすL/T測定がなく、逆転範囲・長文での目標達成・短文のTTFTとDecodeの非退行は評価不能。

[個別速度](LW-speed.csv) のCPU・GPU・RSS・VRAM・Swap・PCIeはPrefill側。CPUは1コア100%、PCIeはNVMLサンプルの推定。詳細な生成側、採択、履歴再利用、各試行の入力ハッシュは[JSON](LW.json)のspeed、診断はqualityとdiagnostic。ids_placement_cpuは選択順ハッシュ、配置ハッシュ、CPU件数の順。tapsは位置・層・対象のFNV-1a。詳細診断は[層別転送](LW-layers.csv)の先頭220 IDに限定。ヒット率はヒット÷（ヒット＋補充＋CPU）。本測定中のExpert別転送、ヒット率、転送と演算の重複は欠測。

## 停止範囲と再現

品質違反で候補を停止したため、W拡大時の実転送削減、8192のLW品質、L/Tの速度、境界3点、Warm、未使用混在文書、連続切替、異常中断・失敗復旧、検索・画像・ツール、32K・100Kは未検証。旧Sの機能確認を移植版の合格とは扱わない。単に閾値を長文側に移して採用する根拠は得られなかった。

Linuxの専用新規ディレクトリにこのコミットを展開する。既存のprofiles/F、logs/long-context-500k-1640のビルド、logs/moe-screen-dec27の保存ソースと実モデルが必要。上流のクリーンビルド単独では再現できない。新しい実行IDで以下を順に実行する。ビルド時は他ジョブの空きを確認する。tfは速度から分離し、tapは失敗時の256再現用。完了済みの同条件はハッシュで再利用し、依存が変わった場合は新規実行に分ける。

```sh
# Linux / fresh copy under ~/project/llm/nano-mac-rpc/long-lw-<unique-id>
cd deployment/nano-eval
python3 -u lw.py reference
python3 -u lw.py build
python3 -u lw.py trial gpu1 256 gpu
python3 -u lw.py trial fid1 256 fid
python3 -u lw.py trial tapS 256 fid
python3 -u lw.py trial tapG 256 gpu
python3 -u lw.py trial tapF 256 fid
python3 -u lw.py cold S 32 128 256 1024 4096
python3 -u lw.py aggregate gpu1 fid1 tapS tapF tapG
```

今回の実行後に集計、依存検証、ポート初期化、進捗記録を整理。整理後の集計は両機でJSONと2本のCSVのSHA256が一致。整理後の起動からの全再走は行っていない。実行時はSのハッシュ取得と専用ビルドを一部並行した。冷間速度測定時はビルドなし。progress.json・progress.md・timeline.jsonl は実行ルート直下。リポジトリには生ログ、全語彙データ、ビルドを含めない。
