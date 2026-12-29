# Nano評価基盤

単一コマンドの [運用手順と判定仕様](EVALUATION.md) と [受け入れ記録](ACCEPTANCE.md) を参照。以下は既存の低レベルCLIの説明。

対象はLinuxのRyzen 7 3700X、RTX A4000 16GB、RAM 62.74 GiB、NemoChonk Nano MXFP4、KV q8_0、1スロット、534528コンテキスト。既存の常用サービスと独立した試験用ビルドを使う。2026-12-27時点の実装状況は以下の通り。

| 状態 | 内容 |
|---|---|
| モック確認済み | 選択、絶対値判定、ノイズ判定、L4への移行と停止、ログ再利用、KVの整合性検査、短縮再生、ID照合、検索位置、重複時間の集計 |
| 実装済み・実モデル未検証 | L0の一部の演算、L3・L4の個別実行、固定列、Sampling計時、ロジット比較、試験サーバーの起動、KV保存・復元、診断ログ集計 |
| 未実装・要追加 | 全演算を網羅するL0キャプチャ、動的学習状態の復元、全区間の依存関係とExpert IDの直接取得、短縮試験の信頼性の自動検証 |

単一コマンドの実機確認は [EVALUATION.md](EVALUATION.md) を参照。L4の正式判定には全ゲートの通過が必要。

## 現状調査

初期調査時の main は 09b0e3bed。比較起点 nano-rpc-base。Linuxの同一HEADで [trial2差分](../design-study/trial2-vs-main.patch) の適用チェックに成功。Linuxの logs/moe-screen-dec27/trial2 に残る実験ソースと複製のSHA-256は一致した。llama-moe-cache.cpp は 92d07372…、internal-ops.cu は 835a7830…、nano-balance.h は 98c21dd…。実験は既存オブジェクトを使い、2ライブラリを優先ロードした。ビルド再現性は未確認。詳細は [設計調査](../design-study/REPORT.md) と [過去の品質評価](../NANO-100K.md)。

| 参考資料 | 条件と解釈 |
|---|---|
| [常用・Zen2](../ZEN2-DECODE.md) | 常用比較は5120 MiB、ubatch 32、CPU 50%。trial2 dynamicは6656 MiB、ubatch 16、8K自然生成の中央値34.27 tok/s。短文の自己再現性に問題があった。 |
| [固定分担・高速候補](../NANO-OVERLAP.md) | 固定50%とdynamicは別系列。40.261 tok/sは固定列での実験値。自然生成や500Kの合格には使えない。 |
| [500K新規入力](../DECODE-40.md) | combinedで4356.99秒、約114.8 tok/s。2048生成まで28.37 tok/s、低速停止。長時間完走の記録はない。 |
| Linux logs/depth40-p0rnwsv5 | ref-250000-r1～r3の249966再利用＋34新規、1024生成のTTFTは0.678、0.911、0.669秒。中央値0.678秒。250000の状態ファイルは同系列とlong-context-500k-1640に存在。 |
| [影踏み](../DECODE-PERFORMANCE.md) | 67応答、104184生成、23.97 tok/s、4596秒はツール待ちを含む。requests.jsonのcurrentは時刻、件数、ファイル名、状態の集計。ID列を復元できる情報は未確認。 |

## 実行手順

Linuxのチェックアウトで Python 3.10以降、C++17、共有ライブラリ版の同一ABI、nvidia-smiを用意する。生成物はGit管理外の専用ディレクトリに作る。以下の最初のブロックだけでモデルなしの検証が可能。

```sh
cd deployment/nano-eval
python3 -m unittest -v
python3 lab.py auto --change long
python3 lab.py L4 --single --metric decode --case 0
python3 lab.py L2 --single --metric work --case 2
c++ -std=c++17 -I../../include -I../../ggml/include -fsyntax-only sampler.cpp probe.cpp
```

以降は将来の実機作業。既存サーバーを使わず、GPUが空いている保守時間に実施する。常用プロセスの停止は別途承認を得る。単一ホスト、loopback 18080、試験専用ディレクトリと専用スロットを使う。試験には初回モデルロードが必要。環境変数の各パスは試験者が絶対パスで指定する。BASEとCANDはそれぞれ独立したビルドのbinディレクトリ。共有ライブラリの配置は実行ファイルと同じ。試験前に実際の依存先をlddで確認する。

```sh
umask 077
mkdir -p "$LAB/capture"
c++ -O2 -std=c++17 -fPIC -shared -I../../include -I../../ggml/include sampler.cpp -ldl -o "$LAB/hook.so"
c++ -O2 -std=c++17 -I../../include -I../../ggml/include probe.cpp -L"$BASE" -Wl,-rpath-link,"$BASE" -l:libllama.so.1 -lggml -lggml-base -lggml-cpu -o "$LAB/probe"
nm -D "$BASE"/libllama-common.so | grep common_sampler_sample
sha256sum "$MODEL"
```

Samplingの動的リンク先はビルドで確認する。フックは既存の [固定列実装](../design-study/evidence/fixed-logits.cpp.txt) のシンボルを使用。試験サーバーに静的リンクされている場合は先に共有ライブラリ化する。別のLD_PRELOADと併用しない。データ生成時のみ試験専用のtokenizerサーバーを起動し、実モデルの語彙数を /v1/models のmeta.n_vocabで確認する。次のコマンドは大量のデータを生成する。

```sh
python3 data.py "$LAB/data" "$ARCHIVE" --model-sha256 "$MODEL_SHA"
```

ARCHIVEは既存prompt.jsonとprompt.u32leのあるディレクトリ。tokenizerサーバーを終了してから実行する。captureは専用の空ディレクトリ。8Kのプロンプトと次の1 IDを使う。実モデルの大きな重みを複製するので、空き容量を確認する。

```sh
python3 -c 'import json,struct,sys; ids=json.load(open(sys.argv[1]))["prompt"]; open(sys.argv[2],"xb").write(struct.pack("<8193I",*ids,ids[-1]))' "$LAB/data/archive-8192.json" "$LAB/ids"
LD_LIBRARY_PATH="$BASE" "$LAB/probe" capture "$MODEL" "$LAB/ids" "$LAB/capture"
python3 setup.py "$LAB/config.json" "$BASE/llama-server" "$CAND/llama-server" "$MODEL" "$LAB/hook.so" "$LAB/probe" "$LAB/capture" "$LAB/data" --vocab "$VOCAB"
```

setup.pyは基準を5120 MiB/32、候補を6656 MiB/16に設定する。候補値は --cache と --ubatch で変更する。双方のCPU分担は0.5。RAMプロンプトキャッシュを無効化し、スロット内再利用を使用する。常用設定との差を先に記録し、常用との比較には同じ設定を明示する。設定を変更したら別の作業ディレクトリを用意する。

```sh
python3 lab.py L0 --execute "$LAB/config.json"
python3 lab.py L1 --execute "$LAB/config.json"
python3 lab.py prepare --n 8192 --index 0 --execute "$LAB/config.json"
python3 lab.py prepare --n 8192 --index 1 --execute "$LAB/config.json"
python3 lab.py L2 --metric decode --single --case 0 --execute "$LAB/config.json"
python3 lab.py L3 --execute "$LAB/config.json"
python3 lab.py auto --change decode --execute "$LAB/config.json"
```

prepareは長さごと、構成ごとに一度だけ行う。L2の全Decode条件には8192、100000、250000、500000の4状態が必要。L4はautoと同じ前提条件を通る。--singleはL2/L4の診断専用。--caseはdry-runで確認した0始まりの番号。--metric は decode、prefill、ttft、e2e、work を繰り返し指定できる。

## 制御

```mermaid
flowchart TD
  A[変更と入力を固定] --> B[L0 演算]
  B --> C[L1 層]
  C --> D[L2 短縮 ABBAAB]
  D --> E{改善または到達と校正}
  E -->|対象なし| F[保存して終了]
  E -->|対象あり| G[L3 自己再現と品質]
  G --> H[L4 対象指標別]
  H --> I[絶対値と回帰の判定]
  B & C & G -->|不合格| F
```

```mermaid
stateDiagram-v2
  [*] --> Pending
  Pending --> Running: 排他ロック
  Running --> Saved: 検証後にディレクトリをrename
  Running --> Failed: 例外または中断
  Failed --> Pending: 新しい試行
  Saved --> Reused: 同じキーと内容ハッシュ
  Reused --> [*]
```

```mermaid
sequenceDiagram
  participant CLI
  participant Server
  participant Sampling
  participant Store
  CLI->>Server: 試験用プロセス起動
  CLI->>Server: 新規入力または状態復元
  loop 各リクエスト
    CLI->>Server: ID列と生成数
    loop 各生成位置
      Server->>Sampling: 通常のSampling
      Sampling-->>Server: 実サンプルまたは固定ID
      Server-->>CLI: SSE
    end
    CLI->>Store: ID照合と計時
  end
  CLI->>Store: 完走した試行を確定
```

結果はresults/report-*.jsonと試行別のresult.json、server.log、telemetry.jsonlに残す。単独診断の結果には diagnostic=true が付く。試行キーは物理条件、構成とバイナリのハッシュ、データmanifest、試行番号、停止条件、評価コードで決まる。同じ条件と停止方針ならDecodeとE2Eの共通試行を再利用できる。再開は同一コマンド。中断したワークロードは先頭から再実行する。失敗した試行はattempt-*に残る。失敗時に自動で上位へ進まない。別の結果ディレクトリを使う並行起動は禁止。

## 評価一覧

- [Nano-Short v1](../Nano-Short/README.md)　正式登録済み。6分野32問、自由生成、コード実行、指示遵守、速度。[初回比較](../Nano-Short/RESULTS.md) ・ [基準台帳](../Nano-Short/references.json)
- [数値評価](EVALUATION.md)　既存の数値品質判定は独立して維持。[L2](L2.md) のFAILに変更なし。
- Nano-Long　長期実開発試験。従来の別管理を継続。

## 評価段階

| 変更 | 推奨 |
|---|---|
| kernel、cache | 全指標。PrefillとDecodeの形状を分ける |
| decode | Decode、E2E、work。Decodeだけ選ぶと低速停止を有効化 |
| prefill | Prefill、TTFT、E2E、work。状態を再作成 |
| sampling | Decode、TTFT、E2E、work |
| long | 長文のL2とL3を必須化。短文の速度だけで判断しない |

L0は10秒、L1は30秒を準備済みの試験時間の目標とする。L0のprobe.cppは実入力の最終16トークンとその次の1トークンについてGGML callbackで独立演算の入力・出力を保存する。同期を伴うため診断専用。連続配置の対応演算を同じデバイスで再生し、出力の完全一致を検査する。CPU→GPU転送は別計時。捕捉対象はMXFP4、Q8、GEMV、GEMM、Attention、Indexer、Top-K、MoE。漏れはmissingに列挙する。単一形状で全種類を得られない場合は追加のキャプチャと対応が必要。計時にはウォームアップ後の3回平均を使う。モデル初期化、重みの配置、キャッシュ状態は実サーバーと異なる。L1は4、8、17、22、30、32を初期候補とし、モデルのis_recr、処理時間、ヒット率で代表性を確認する。

L1の内蔵再生は単一コマンドが作成した layer_library と layer_ids_sha256 を使用する。setup.py で任意のバイナリを指定する場合は layer_adapter の絶対パスと artifacts のSHA-256を追加する。実行契約は adapter request.json response.json。各phaseと層番号nameの組についてms、reference_sha256、output_sha256、stateの配列を返す。stateにはactivation、kv、indexer、router、experts、cacheを含める。MQA/GDPを含む層の入出力、KV更新、分担と合流を通常推論に照合する。外部アダプタの検証は返却メタデータの整合性まで。

L2の状態は /slots/0 のsaveとrestore。llama-context.cppのstate_seq_write_dataからhybrid、recurrent、hybrid-idxの各state_writeに進む。Attention KV、GDPの再帰メモリ、Indexerは対象。CRF、MoE重みキャッシュ、dynamicの学習状態の保存経路は確認できない。復元前に40入力・128生成で標準化し、末尾34 IDを除いた接頭辞を復元して入力全体を送信する。接頭辞全数の再利用を要求する。復元時間は別欄。状態キーはモデル、構成、ライブラリ、入力ID、形式を含む。変更した場合は再作成する。追加の34 IDは毎回新規処理する。短縮目標は8K、100K、250K、500Kの順に30、60、120、180秒。256～1024生成と500Kの2048生成を使う。

L3は全語彙FP32を位置0、8刻み、末尾に保存。基準の再実行を先に比較し、続いて候補を比較する。平均KL≤0.001、P99 KL≤0.01、Top1一致率≥99%、平均NLL悪化≤0.01を各入力に適用。基準が自己再現に失敗したら止める。非決定性を調査し閾値は維持する。機能試験は [データ仕様](DATA.md) を参照。

L4は各条件3回の中央値。Decodeは復元500K/2048の中央値40以上で移行。500000の新規入力から16384、32768生成の双方で40 tok/s以上。Coldは再利用0、切り捨てなし。Prefillは500000新規で250 tok/s以上。Cold TTFTは500000で2100秒以内、Warmは500000＋34で1秒以内。8K～500Kの履歴に34、256、1024追加、100K＋4096/16384、250K＋8192、500K＋16384と接頭辞の中間変更を含む。E2EのColdは以下の各条件で判定する。

| 入力 | 生成 | 上限秒 |
|---:|---:|---:|
| 256 | 512 | 15 |
| 8192 | 2048 | 90 |
| 100000 | 16384 | 840 |
| 250000 | 16384 | 1440 |
| 500000 | 16384 | 2520 |
| 500000 | 32768 | 2940 |
| 100000 | 100000 | 3000 |

workは累計100000生成で2400秒以内。必要実効速度は約41.67 tok/s。targetが空の条件は診断。正式条件に2回失敗したら残り1回は省く。Decode専用時は1024窓が連続2回30未満で停止する。短縮条件で明確な悪化がある指標は昇格しない。他の指標は独立に判定する。全目標を測定し、すべて合格し、回帰がない場合だけauto_adoptが真になる。配備は手動。

## 計時と校正

Aは基準、Bは候補。ABBAABで各3点。試験ごとに新しいプロセスを使い、work内だけ継続する。ノイズ幅は各系列の最大値と最小値の差の大きい方。観測範囲に基づく暫定値。changeは速度なら候補−基準、秒なら基準−候補。gapは正なら不足。改善はretainedに残す。正式目標に改善率を使わない。

configのcalibrationは指標ごとに複数構成の短縮値と通常値を対にした配列。例えば {"decode":[[短縮A,通常A],[短縮B,通常B]]} の各値を数値で置換する。短縮と通常で同じ単位を使う。workでは累計時間を生成数で割り、同一単位にする。入力履歴と状態引継ぎが一致するか照合する。1K、4K、16Kの各版を完全版の対応区間と比較し、構成間の順位を確認する。相対誤差3%以内かつ明確な順位逆転なしを条件とする。単一コマンドではPrefill、TTFT、Decodeの一部は短縮試行から校正する。比較データが不足する指標は設定に校正値がない場合に昇格しない。

TTFTは送信開始から最初の生成IDを含むSSEまで。E2Eは応答の読み取り完了まで。サーバーのprompt_msはキャッシュ処理などを含み得る。predicted_msは初回サンプル後の生成区間。速度は生成数−1を使う。ms/tokenは1000/速度、目標25ms。Prefillは新規数/秒、目標秒は新規数/250。その他はE2Eから両区間を引いた推定値。TTFTは加算しない。SSE間隔は通知時刻で、欠落や同時通知時はnull。Samplingの時刻はサーバー内で独立に採取する。フック計時には通常処理と固定ID置換、ロジット保存を含む。

analysis.py trial2 LOG はcount-sample.cpp.txtを使った診断ログ専用。analysis.py trace FILE --candidate FILE は同一時計のspansを集計する。各spanにphase、layer、op、begin、end（ms）、id、after（依存ID配列）を指定する。任意のroutesにはlayerとexpertを指定する。CPU/GPUの同時区間をoverlapに一度だけ計上。依存経路を明示した区間に限りクリティカルパスを計算する。GPU補充のMiB/tokenはtrial2の重み転送量で、PCIe全体の値とは異なる。未取得の指標は空欄。通常試験と診断試験を別に実行し、同一条件の中央値差を計測負荷として記録する。analysis.py trend RESULTは先頭と末尾の窓の低下率を算出する。

既存方式との時間比較は同一構成・同一入力で準備、モデルロード、測定、集計を個別に実時計で記録し、初回と再利用時を区別する。旧方式の全長試験と短縮試験の累計秒を比較する。準備費用を含む総秒と試行数あたりの秒を併記する。過去の別条件の値から短縮率を算出しない。
