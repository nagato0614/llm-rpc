# Nano-Short v1

正式登録済み。初回の[比較報告](RESULTS.md)と[固定基準台帳](references.json)を参照。Pは公式cf11ccf42、Sは FSM1-087c743c6ecb。候補の例は `./run-nano-short.sh --candidate l2-original`。変更のない候補は既存の有効回答も再利用する。登録済みのP/Sと同じ実行環境、Linuxに保存した実行ID 20261230-032838-87d1c8 の生データが必要。

Nano 95B A7B Preview MXFP4 の短期回帰試験。実行場所は Mac の ~/project/llm/Nano-Short。既存の Nano-Long と独立して動く。Linux専用の試験領域は ~/project/llm/nano-short-v1。常用サービスの停止・更新は行わない。モデルの数値品質基準は従来どおりで、未修正L2はFAIL。

## 実行

Macで Python 3.10、pyarrow、curl、rsync と既存のSSH設定を使用。LinuxはRyzen 7 3700X、RTX A4000、CUDA 13.2、CMake 3.31.8、Python 3.10、bubblewrap、prlimit、既存の保存ソースとReleaseオブジェクト、profiles/F、GGUF 3点が必要。SSH経由で専用プログラムを実行し、HTTPはLinuxの127.0.0.1だけを使用する。

```sh
cd ~/project/llm/Nano-Short
./run-nano-short.sh --self-test
./run-nano-short.sh --baseline plain,stable --candidate l2-original
./run-nano-short.sh --candidate l2-original
./run-nano-short.sh --resume RUN-ID
./run-nano-short.sh --regrade RUN-ID
```

前二構成の既定値はplain,stable。profiles.json に別名を追加できる。kind は upstream、stable、layerwise。後二者は保存済みの配備を土台に使う。任意の追加引数はargs、環境変数はenv。既存の名前と設定を無断で上書きしない。stableの実体が変わると照合が失敗するため、更新後の配備台帳、起動記録とライブラリの照合先を新しい版として更新する。

## 構成

- P は https://github.com/ggml-org/llama.cpp.git の cf11ccf42ac683a251039bb1353d98f52855d5b3。取得時の公式HEAD 333ab2e26dcde7a169f85dade54aa1de3845265d の祖先。派生版の固定タグ nano-rpc-base と同じコミット。初期の手元環境全体が同じだったとは仮定しない。build.sh が別cloneでRelease、CUDA sm_86、標準最適化を使用する。投機なし。公式のCPU MoEと5120 MiBキャッシュを利用する。容量不足で起動不可の場合のみctxを16384に縮小しcapacity.logに元の記録を残す。
- S は start-codex-nano.sh 既定stable、start-nano-fast.sh、nano-profiles.py、linux-baseline.sh のFSM1。FS、MTP-1。元の S-1798556169334337658.args.json の観測用LD_PRELOADとMTP_DIRを除外し、一時キャッシュとポートを専用化する。
- B は long-lw-292233-l2 の B-1798556346749179964.args.json、source-record/e2f8b3eb… の単面版。relink.py が保存入力を照合して元の2ライブラリを再現する。SWEEPの8K中央値276.30 tok/sは既存の別測定。元のBのbatch 8192を今回の指定256に揃えるため、本試験で同じ速度を期待する根拠には使えない。S/Bともctx 534528、ubatch 32、GPU側MoE 5120 MiB、CPU share 0.5。経路はLWREQUESTとLWBEGIN/LWENDから集計する。profiles.py は保存された品質診断起動から LW_CHECK を取り除き、速度試験時の NANO_LW=1、NANO_LW_GPU=1、LW_FACES=1 を使用する。LW_CHECK は値が0でも重み全量の読み戻し照合を起動するため、変数自体を設定しない。
- 共通で入力の切り捨てなし、KV K/V q8_0、1スロット、8スレッド、temperature 0、seed 42、reasoning low、EOS有効。各問は独立した /v1/responses のストリーム。ツールは宣言のみ。テンプレートの展開とtokenize結果、Responsesの入力数、実測prompt_nとcache_nを照合する。

## 問題と採点

sources.json は固定取得元・ライセンス・SHA-256。public.py は公式のGSM8K test行番号、HumanEvalの数値ID、cais/mmluの各test行番号を昇順母集団とし、集合ごとにPython Random(42).sampleで抽出してID順に整列する。いずれも0始まり。cases.py の手製14問と合わせてbank.sha256で固定する。長文資料は日本語の運用ノートとCPython 3.10.13の実装抜粋を混在させ、実テンプレート込みの目標長から3.5%以内に調整。全問を初回生成前にledger.jsonに確定する。モデルに送る情報は各問のrequestだけ。正解、公式テスト、採点器は渡さない。

|分野|問数|確定生成上限|判定|
|---|---:|---:|---|
|GSM8K|6|512|末尾の数値を桁区切り、符号、小数を正規化して照合|
|HumanEval|6|768|指定関数全体を提出。単一コードフェンスも可。公式checkを単発実行|
|MMLU|6|128|指定3科目各2問。選択肢1文字、括弧や末尾ピリオドを許容|
|長文検索|4|128|2Kと8Kで冒頭1値または中間と末尾2値。順序を含め空白分割で一致|
|ツール|6|192|名前・引数・型・回数を照合。不足時は人数の質問、不要時は15だけ|
|JSON|4|256|標準JSONを全文解析。重複キー、余分な文、型や配列順の相違を拒否|

上限には思考とツール引数を含む。上限でも有効回答があれば同じ規則で採点し、空回答は落とす。生成コードはLinuxの新しい名前空間で読み取り専用のPythonランタイムだけを公開し、環境変数を消去、ネットワークとホストのプロセス・ファイルから分離。CPU 2秒、実時間5秒、仮想メモリ256 MiB。例外・タイムアウトは不正解。

## 証跡

前半P→S→B、後半B→S→P。各16問でプロセスを作り直し、ブロック内のMoE履歴は維持。初回の基準構築は90分目安、180分上限。準備・ビルド・専有待ちを除き、起動と採点を含む。前半PでS/Bそれぞれに60分、前半SでBに60分を確保する。登録後は references.json が指すPと版付きSの4ブロックを照合し、候補32問だけを15分目安・30分上限で実行する。基準が不一致なら明示的に止める。再開は同じ実行IDのbudget.jsonを引き継ぐ。実行中断で未確定のブロックは履歴を作り直す。採点失敗による再生成は行わない。採点器の修正だけならregradeで保存回答を使う。

runs/実行ID/ に設定、バイナリ・実ロード先・環境・問題台帳、ブロック別の入力ID、応答イベント、回答、サーバーログ、資源標本、判定・比較・差分を保存。公開リポジトリには個別問題データ、モデル、ログ、生成回答、ビルド、実行状態を含めない。各ブロックの再利用は構成ハッシュ、入力と順序、回答履歴、証跡ハッシュを照合する。問題または実効設定の照合失敗時は結果を混ぜない。


## 時間見積もり

Linuxで python3 progress.py runs/実行ID を実行すると、完了数、残り入力、生成上限、推定終了時刻と全応答上限時の時刻を表示する。推定には同じ構成の完了分の合計Prefill・Decode速度、生成上限消費率、完了ブロックの起動・終了等の平均を使う。3問未満の構成は先行構成の値を仮置きする。処理中の要求は未完了1件として数える。時刻は日本時間で、速度変化やエラーによってずれる。

初回登録時は python3 audit.py runs/実行ID で6個の専用プロセス、キャッシュ、テンプレート、ロード先、各問のID列・実応答・イベント・集計・処理時間を照合する。保存したmanifestと回答はLinux専用領域に残す。登録後に参照できるのは照合を通った同じ基準だけ。

## 初回測定の訂正

初回に品質診断記録からLW_CHECKを取り込んだため、転送ごとにGPUの重みを読み戻していた。利用者の指示でP/Sの全記録を照合し、Bだけを2ブロックとも再測定した。初回Bはdiagnostic-lw-checkに保存し、正式比較から除外した。初回も再測定もbatch 256。起動・採点・診断試行を含む累積2867.3秒。初回計測開始後に時間規則が変更された。最初のプロセスは旧上限内で終了し、再測定には累積180分上限を適用した。診断の再実行は不要。

初回使用版では品質診断起動を再現する場合もあるため、実行はrun-nano-short.shから行う。保存された起動記録を読むruntime.pyの後、profiles.pyのeffectiveが速度用環境を確定する。保存済み結果の照合はLinuxの専用領域でpython3 check_reuse.pyを使用する。隔離した一時領域でサーバー起動を禁止し、固定P/Sと同じBの再利用と判定再現を検査する。

## 未修正単面の batch 8192 比較

```sh
cd ~/project/llm/Nano-Short
./run-nano-short.sh --candidate l2-b8192
```

登録済みのP・S・Bの全6ブロックを固定し、欠落・変更があれば推論前に停止する。Cの変更はBの -b 256 を 8192 に置き換えるだけ。実装は llama_n_batch(ctx_tgt) を窓上限に使う。LW_CHECKは環境から除去する。起動ごとに実引数・ライブラリ・テンプレートを確認する。事前検査で登録済み設定と凍結台帳を照合し、生成前に各16問のID列を照合する。既に有効なCが揃っていれば再利用する。

runs/実行ID/ の REPORT.md と CHAT.md は採点と再採点結果、l2-*-transfers.csv/json は各窓の行数と転送、comparison/ は公開可能な4者比較。サーバー終了後に python3 wide.py runs/実行ID だけで既存データを検証・再集計できる。実行IDの兄弟ディレクトリに元の基準が必要。CPUは /proc/stat のホスト全体、RAMは MemTotal−MemAvailable、GPUとVRAMは nvidia-smi のデバイス全体。約0.5秒間隔の標本を生成要求の時間帯で抜き出す。各ブロック全体の集計には起動・終了も含む。時間はサーバーのprompt_ms、predicted_msとクライアント側のストリーム初回イベント・終了時刻を使う。Decodeは各応答の先頭を除外し、全確定数による値も併記する。

[測定結果と4構成の全問比較](results/l2-b8192/README.md)
