# Nano の Codex 圧縮と KV 再利用

実験版。数値品質は基準未達のため、通常起動では無効。測定結果は [REPORT.md](REPORT.md) と [RESULT.json](RESULT.json) に収録。

## Mac で選択する

`./start-codex-nano.sh --kv-reuse on` で今回の起動だけ有効にする。例は `./start-codex-nano.sh --profile stable --kv-reuse on -C ~/project/my-app`。省略または `--kv-reuse off` で元の 500K / 450K 設定と直接の SSH 転送を使う。Linux 側のサービス設定、Codex 本体、共有設定ファイルは変更しない。

有効時は 100,000 トークン枠、自動圧縮 95,000、ストリーム待機 40 分。gateway.py は起動ごとに Mac の loopback 動的ポートで直列に中継し、直前の要求をメモリだけに保持する。入力数を SSH 経由で Nano に確認し、生成上限を残枠に収める。変更後の入力が 95,000 を超える場合や条件不一致時は元のツール構成を使う。入力だけで 100,000 以上の場合は切り捨てずに拒否する。実際の再利用量はサーバーのスロット状態にも依存する。

`./start-codex-nano.sh --kv-reuse on --check` は接続と短い推論の確認用。圧縮自体を発生させる試験は以下の独立した評価を使う。

## 再現

Linux の既存 B 環境で、このディレクトリから `python3 run.py` を実行する。CPU や GPU の他ジョブがないことを確認してから行う。通常の起動ロックとセッションロックを非ブロッキングで取得し、GPU 計算プロセスまたは llama-server があれば中止する。常用サーバーを自動停止しない。ポート 18263 は Linux loopback 専用。CLI からは別の動的 loopback ポートへ接続する。

- 前提は ~/project/llm 配下の検証済み profiles/B、nano-profiles.py、モデル、.tools/codex-local/target/debug/codex 0.180.0、nano-mac-rpc の src-cache と build-cuda-rpc-cache の flags.make、g++、bwrap、Python 3.10 以降。probe.cpp は B の C++ ABI に依存する。別版には流用しない。
- run.py は一時ディレクトリ内で計測用共有ライブラリをビルドし、専用プロセスだけに LD_PRELOAD する。単一スロット、直列テキスト要求に限定。バイナリや既存ビルドは書き換えない。SIGINT、SIGTERM、SIGHUP と通常の例外でサーバーを終了し、一時ホームとログを削除する。強制電源断などは対象外。
- bwrap 内の空の CODEX_HOME から実 CLI で通常要求、ツール実行、圧縮、継続を確認する。標準入力は閉じる。圧縮閾値は 7,800、上限は 100,000。実 CLI と固定履歴の試験は別。実 CLI のツール定義とメタデータを使い、日本語文書、コード、ツール結果、開発制約を含む固定履歴を構築する。最初の通常出力・要約・直後の出力をメモリ内で固定し、後続の比較に同じ履歴を渡す。各試行の要約自体も独立に採点する。
- adapter.py は同じセッション、スレッド、ターン、ウィンドウ、インストール、モデル、指示、履歴が揃う明示的な compaction に限定する。元の要求は更新しない。ツール定義を表示しても tool_choice は none。試験用ゲートウェイは変更後の入力が 95,000 を超える場合に元の要求を選ぶ。5,000 の生成余裕は保守的な実験設定であり、全要約の完了保証はない。
- 計測は /v1/responses/input_tokens とストリームの usage、timings を照合する。E2E は推論 HTTP 送信から SSE 終了まで、TTFT は最初の delta まで。入力カウント、CLI 起動、ツール実行、計測後のリソース取得は含まない。RAM はサーバー RSS、VRAM は同 PID の nvidia-smi、追加ディスクは一時ツリーの割当済みファイル容量。いずれも各要求の直後で、瞬間最大値ではない。
- probe.cpp は get_common_prefix、get_reuse、common_sampler_sample を観測する。再利用可能数は共通長、入力長−1、状態制約による上限の最小。キャッシュ無効なら 0。損失は可能数−実績、効率は実績÷可能数で分母 0 は null。共通部分が短くなる損失は別途 LCP と新規入力で確認する。mismatch は 0 起点。片方が完全な接頭辞なら null。old_ids と new_ids は offset から最大 7 個。
- 数値対照では同じ入力 ID 列を確認し、先行出力を最大 96 ID まで強制する。語彙全体の未加工 logits はプロセス内のみ。KL は無効側から試験側、NLL 差は試験側−無効側、P99 は nearest rank。性能集計から除外する。
- partial.json は要求単位の進捗、evaluation.json は最終判定。終了値 2 は条件未達、例外は計測失敗。通常要求の重大な退行は今回の便宜上、初回・通常・継続の E2E 合計中央値が 5% 超増加とした。短縮判定には全体と圧縮＋直後の両方で最遅の修正版が最速の修正前より速いことを求める。8K 専用で、合格しても長文試験や常用配備を自動開始しない。
- オフライン検査は `python3 -m unittest -v`。実行時の JSON、ビルド、ログ、ホームはコミットしない。
