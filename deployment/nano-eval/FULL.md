# Nano 一括評価

入口は Mac または Linux の ~/project/llm で `./evaluate-nano.sh --full`。Macからは専用SSH鍵と登録済みホスト鍵で Linux の同じ評価器を実行する。実機は Linux。通常の候補選別には従来のオプションを使用する。

## 既設資産

- Linux の ~/project/llm/nano-mac-rpc/src-cache に main と nano-rpc-base。~/project/llm/nano-mac-rpc の fast-runtime、profiles、logs にビルド済みの A・B、再リンク用オブジェクトと入力アーカイブ。evaluation.json に固定したモデルのSHA-256を照合する。
- Python 3.10以上、C++、CUDA、CMake、NVIDIAドライバ、systemdユーザーセッション、bwrap、ローカルCodexのビルド済みCLI。Lighthouse-STの5ファイルと .tools/nano-st/env のPlaywright、.tools/nano-st/browsers のChromium。
- 入力解析はMacのローカルCodexセッションとLinuxの nano-fast.service のjournalを使用する。Macの入口からセッションの計数と再生素材をSSH標準入力で送る。Linux単独の入口では ~/.local/state/nano-full に保存した history.json と replay-input.json を読む。過去のセッションを特定できない場合は解析不能を記録する。
- 専用サーバーは127.0.0.1の18080。GPUが使用中なら最大3時間待つ。通常サービスは停止しない。L0のキャプチャは片側約85GiB。モデルの読み込み、100Kの履歴生成、KV保存、Logits取得に長時間を要する。

## 成果物

~/.local/state/nano-full/runs/実行ID に summary.json、stages.csv、CHAT_REPORT.md と工程別の結果を保存する。objects に開発・再生等のチェックポイント、formal/prefill100 に実機条件別の生データを保存する。これらはすべて非公開。GitHubで共有するのは実装と手順のみ。

`--full --dry-run` は条件一覧、`--full --force` は新規測定、`--resume` は既存キャッシュから全工程を再評価する。`--monitor` は最新報告、`--compare ID1 ID2` は2件の集計を表示する。個別の `--analyze-session`、`--verify-isolation`、`--agent-bench lighthouse`、`--replay` は診断用途。

## 判定と限界

prefill100 はBと同じBの再リンク版を比較し、品質比較はAを基準にする。L0とL1、L3に不合格や保留があっても後続を続行する。L4はこの場合に参考扱いとなり、採用判定から除外される。短縮試験の改善不足、絶対目標未達も続行する。終了コード0は合格、1は不合格または未完了。

L5-Aはセッションの累計使用量を検証し、サーバーのリクエスト単位の生成数・時刻と照合する。Codexのツール終了後のイベント時刻はコマンド実行時間を含むので、開始時刻を使う。時刻許容差は3秒。速度は処理トークン合計を対応時間合計で割る。分類は操作名から推定し、生成内訳の計数なしはUnknown。過去の初回STやTTFTは保存されていない場合にN/Aとなる。

L5-Bは保存済みの要求とツールの入出力を再トークン化して切り出す。過去の完全なAPI要求や過去KVの復元はできない。固定列との先頭一致数は自然生成の参考指標であり、ST合格率とは別の値。

L5-Cの採点対象は新規セッションのindex.js。修正時は同じ試行のIDで会話を継続する。手動項目は別評価。専用ホーム、CLIとブラウザ、ST一式のハッシュを記録する。自動テストと推論サーバーは別プロセスで動作する。


## 外付けSSD

Linuxで ~/.local/state/nano-full/ssd.json にマウント先とUUIDを登録すると、評価結果、入力、キャプチャ、KV、再利用用成果物を外付けSSDに保存する。従来のパスはリンクで維持し、実行用ライブラリ、ビルド、Codex専用ホーム、排他ロックはLinux側に置く。exFATではファイル単位のアクセス権限が保持されないため、評価資料を含むSSDは非公開で管理する。接続先のUUIDまたは読み書き状態が異なると評価を開始しない。

既設データの移行は評価停止中に行う。move_results.py は先にコピー済みの正式キャプチャを保存済みSHA-256と照合し、残りの結果をコピー・検査してから各ディレクトリをリンクへ置き換える。内蔵側の移行記録は ~/.local/state/nano-full/migration に保存する。未完了の場合は評価を開始しない。
