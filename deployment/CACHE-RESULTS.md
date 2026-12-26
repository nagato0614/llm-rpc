# RPC経由のMoEキャッシュ試験

更新: 2026-12-26T10:14:41.541080+09:00

MoEキャッシュの初期化、実生成、Nano Codexのファイル修正と6件のテスト、画像入力は成功しました。ただし速度・CPU時間ともキャッシュなし修正版が有利だったため、常用にはキャッシュなしを選びます。キャッシュ有効版の設定とコードは再現用に残します。

元のソース・ビルドは保持し、`src-cache/` と `build-*-rpc-cache/` に局所修正版を作成。両PCで同一パッチのファイルSHA-256を照合しています。
`patches/rpc-moe-cache-v2.patch` が差分、対応するJSONが基点のコミットとファイルハッシュです。外部モデルや推論サービスは使用していません。

## 実装

- RPCが実機のCPU/GPU種別を返し、リモートCPUを明示指定できるよう修正。リモートCPUにはMacのホストバッファを割り当てません。
- リモートCPUの重みをMoEキャッシュの対象にし、キャッシュミスのCPU処理を既存のグラフへ残します。
- Linux内のCPU/CUDA間のコピーを、Linux内で完結するRPCコピーに変更。キャッシュへのエキスパート転送もこの経路を使います。
- コピーを順序付きキューへ送り、コピーごとの応答待ちを省きます。RPCプロトコルは局所版14。元の12や初版13と混用せず、両端を同じ局所ビルドで起動します。
- キャッシュの選択・LRU制御はMac側です。GPU内だけで制御する方式ではなく、層ごとの制御通信は残ります。

## 比較

入力40トークン、出力上限128、コンテキスト8192、temperature=0、seed=42、low。各3回、直後のプロンプトキャッシュ再利用を別計測。MoEキャッシュ自体はリクエスト間で保持します。
転送修正版は元と同じ層配置・CPU4スレッド。キャッシュ版はMetal側の16層を維持し、Linux側の残りをCUDAで処理、エキスパート原本をLinux RAMへ配置。キャッシュ10240 MiB、CPU-share=0.5、CPU8スレッド、ubatch32です。キャッシュだけの差を単独で測った比較ではありません。

| 構成 | プロンプトキャッシュ | 回数 | TTFT秒 | 生成tok/s | 完了秒 |
|---|---|---:|---:|---:|---:|
| 転送修正・キャッシュなし | cold | 3 | 2.54 | 9.61 | 15.83 |
| 転送修正・キャッシュなし | reuse | 3 | 2.39 | 9.36 | 15.94 |
| 転送修正・MoEキャッシュ10 GiB | cold | 3 | 4.38 | 3.59 | 39.24 |
| 転送修正・MoEキャッシュ10 GiB | reuse | 3 | 3.07 | 3.65 | 36.80 |

Linux CPU使用率は16論理CPU全体を100%とした値です。通信量はNIC全体のカウンタであり、SSH推論だけを抽出した値ではありません。

| 構成 | Linux CPU平均 | CPU最大 | CPU時間合計 | CUDA平均 |
|---|---:|---:|---:|---:|
| rpcfix-no-cache | 11.16% | 17.19% | 182.26秒 | 3.64% |
| rpc-moe-cache | 21.44% | 25.16% | 796.50秒 | 4.15% |

両条件とも出力は合計768トークン。CPU時間はRPCプロセスの全スレッド分を合算し、同じ測定窓の入力処理・待機周辺も含みます。

- rpcfix-no-cache: `{"cpu_mean_percent_all_logical": 11.157309030978027, "cpu_peak_percent_all_logical": 17.186049494380708, "cpu_seconds": 182.25999999999993, "window_seconds": 102.09748125076294, "cuda_mean_percent": 3.6407766990291264, "cuda_peak_percent": 20.0, "network_mib": {"enp5s0": {"rx_bytes": 0.0, "tx_bytes": 0.0}, "enx84e8cb7ea060": {"rx_bytes": 158.37113094329834, "tx_bytes": 304.8193778991699}}, "rpc_graphs": {"graph_compute:device1": 30, "graph_compute:device0": 15, "graph_recompute:device1": 1512, "graph_recompute:device0": 756}, "metal_gpu_time_delta": {"48001": 17006777834}}`
- rpc-moe-cache: `{"cpu_mean_percent_all_logical": 21.438505278748693, "cpu_peak_percent_all_logical": 25.162507294323888, "cpu_seconds": 796.5000000000003, "window_seconds": 232.20669078826904, "cuda_mean_percent": 4.145922746781116, "cuda_peak_percent": 37.0, "network_mib": {"enp5s0": {"rx_bytes": 0.0, "tx_bytes": 0.0}, "enx84e8cb7ea060": {"rx_bytes": 425.13403701782227, "tx_bytes": 517.0283260345459}}, "rpc_graphs": {"graph_compute:device1": 273, "graph_compute:device0": 579, "graph_recompute:device1": 13608, "graph_recompute:device0": 26460}, "metal_gpu_time_delta": {"48846": 19483849834}}`

CUDAのグラフ実行呼び出しは、測定全体でキャッシュなし 771回、キャッシュあり 27039回でした。入力処理も含むカウントです。Mac側でのキャッシュ選択によりGPU計算が細かく分かれ、制御・同期の負担が増えています。GPU内で制御するキャッシュ方式は今回の対応範囲に含みません。


## cache-trial-result.json

- 状態: `validated`。詳細は `state/cache-trial-result.json`。
- 10.52.419.703 I llama_moe_cache: ubatch <= 8: hits = 251782, misses = 15088 (7541 on the CPU), hit rate = 94.35%, uploaded = 24056.06 MiB
- 10.52.419.709 I llama_moe_cache: ubatch  > 8: hits = 80546, misses = 22295 (829 on the CPU), hit rate = 78.32%, uploaded = 68422.88 MiB
- Nano Codexのファイル修正・6件のテスト: True
- 画像応答: A red circle on the left and a blue square on the right.

## cache-selection.json

- 状態: `complete`。詳細は `state/cache-selection.json`。
- 常用設定の選択: `rpcfix-no-cache`。`state/distributed.json` に反映。
- 常用設定でもNano Codexのファイル修正と6件のテストが成功。

## 操作と制約

普段の起動: `/Users/toru/project/llm/start-nano.sh`。選択した常用構成のMacサーバー、Linux RPC、SSHトンネルをまとめて起動します。
元へ戻す場合はNano Codexを終了し、`configs/mac-host-before-cache.json` を `state/distributed.json` へコピーして `start-nano.sh --restart` を実行します。
キャッシュ有効版（コンテキスト8192）は `configs/mac-host-cache-trial.json`、選択した常用修正版（コンテキスト65536）は `configs/mac-host-cache-selected.json`。設定変更後は `start-nano.sh --restart` で再初期化します。両PCを個別に起動する必要はありません。
局所変更の検証対象はこのNanoと小さい転送テストです。他のモデル・複数クライアント・長時間稼働は未検証。長文の初回入力とキャッシュ容量・CPU割合の最適値は、この短文比較だけでは判断できません。

## 初版からの修正

最初の同期コピー版（プロトコル13）は128トークンの生成1回で約1.10 tok/s、キャッシュヒット率88.52%でした。キャッシュが働いてもコピーごとの応答待ちが重いため、順序付きの非同期コピーへ修正しました。この初版の測定は上の最新版の比較表に混ぜていません。
記録: `logs/benchmark-rpc-moe-cache-20261226-094705/`、`logs/server-20261226-094433.log`、`state/cache-trial-attempt2.json`。

## 最終稼働確認

- 点検時刻: 2026-12-26T10:14:01.791294+09:00
- Macホストの局所修正版が稼働。モデルはnano-localのみ、コンテキスト65536、Linux RPCは4スレッド、MoEキャッシュは常用では無効。
- APIは127.0.0.1:18080、RPCはLinux側127.0.0.1:50052、PC間はSSHトンネル。Linuxの8080と元の通常サービスは停止状態。
- 普段の単一コマンドを再実行し、Macの同じサーバーPIDを維持することを確認。
- 両端の修正ファイルSHA-256は一致し、元のLinux起動スクリプト・APIプロキシは作業前のSHA-256から不変。
- vm.swapusage: total = 1024.00M  used = 0.12M  free = 1023.88M  (encrypted)
- API・プロセス・待受・GPUメモリ・ソースハッシュの詳細: `state/runtime-audit-cache.json`。Linux側のログ控えは `logs/linux-snapshots/`。
