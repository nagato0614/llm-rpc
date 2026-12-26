# Nano 2台構成の実測結果

このページは初期構成の測定記録です。MoEキャッシュ対応と転送修正後の結果は [CACHE-RESULTS.md](CACHE-RESULTS.md) を参照してください。

更新: 2026-12-26T09:17:09.479045+09:00

Macホストの `llama-server` とLinuxのCUDA・CPU RPCを使用。既存の設定・認証情報・ビルドは保持しています。
同じNano GGUFを使用し、別モデルや外部推論サービスへの切り替えは設定していません。

## 判定

Macが推論ホストのまま、同一リクエストでMetal・Linux CUDA・Linux CPUがモデル本体を計算する構成は動作しました。速度はLinux単体を下回り、計画の「5%以上高速化」という採用基準は満たしていません。
短文生成はLinux単体約25 tok/sに対して2台構成約8.2 tok/s、長文生成は約7.3〜7.5 tok/sです。ホストをMacにするという指定を優先し、2台構成を試験用として残します。
常用候補はLinux RPCを4スレッド、コンテキスト65536、既定出力上限32768（--predict）に設定。8スレッドと短文生成速度は同程度でCPU負荷は低下しますが、長文の初回入力処理は約159秒から約237秒へ遅くなります。CPU平均はLinux単体より常に低いわけではなく、1依頼当たりのCPU時間も削減できていません。
分散ではMoEキャッシュを無効にして静的な層分割を使います。既存MoEキャッシュのCPU判定・ホストメモリ前提はRPC CPUと一致せず、4 GiB設定をそのまま移植していません。RPCの低いCUDA稼働率と大きな通信量も確認しました。同じLinux上のCUDA→CPU間の活性値もMacを経由するログがあり、RPC往復の負担があります。各要因の速度寄与を個別に切り分けた比較は未実施です。

## 同一条件での速度比較

比較時のコンテキストは両方8192、入力は短文40トークン／長文7954トークン、出力上限128、温度0、seed 42、推論強度low。各組合せを3回測定しました。
プロンプトキャッシュは両方RAM 1024 MiB・ディスク4096 MiBで、専用の別ディレクトリを使用。初回列は `cache_prompt=false`、再利用列は直後の同一入力です。
Linux単体は8スレッド・MoEキャッシュ4096 MiB・キャッシュミスのCPU処理割合0.5。分散は層配置で両GPUとLinux RAMを使い、MoEキャッシュは無効です。このCPU割合はOSのCPU使用率上限ではありません。

| 構成 | 入力 | キャッシュ | 回数 | TTFT秒 | 入力tok/s | 生成tok/s | 出力tokens | 完了秒 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Linux単体 | 短文 | なし | 3 | 1.09 | 40.16 | 24.99 | 128 | 6.12 |
| Linux単体 | 短文 | 再利用 | 3 | 0.27 | 24.17 | 25.78 | 128 | 5.13 |
| Linux単体 | 長文 | なし | 3 | 79.96 | 99.57 | 25.24 | 128 | 84.83 |
| Linux単体 | 長文 | 再利用 | 3 | 0.27 | 21.00 | 25.67 | 128 | 5.16 |
| 2台・CPU8 | 短文 | なし | 3 | 2.16 | 20.29 | 8.19 | 128 | 17.49 |
| 2台・CPU8 | 短文 | 再利用 | 3 | 1.65 | 2.69 | 8.19 | 128 | 17.02 |
| 2台・CPU8 | 長文 | なし | 3 | 159.10 | 50.05 | 7.48 | 128 | 175.33 |
| 2台・CPU8 | 長文 | 再利用 | 3 | 2.43 | 1.79 | 7.42 | 128 | 19.37 |
| 2台・CPU4 | 短文 | なし | 3 | 2.42 | 17.96 | 8.19 | 128 | 17.76 |
| 2台・CPU4 | 短文 | 再利用 | 3 | 1.94 | 2.26 | 8.19 | 128 | 17.29 |
| 2台・CPU4 | 長文 | なし | 3 | 236.52 | 33.65 | 7.38 | 128 | 253.57 |
| 2台・CPU4 | 長文 | 再利用 | 3 | 2.27 | 1.93 | 7.27 | 128 | 19.56 |

数値は中央値です。TTFTは最初の生成トークンまでで、推論トークンも含みます。再利用時の入力tok/sはキャッシュ後に再計算した4トークンに対する値で、全入力の処理速度ではありません。
比較は計測用ログを有効にした試験構成です。常用設定のコンテキスト・ログ設定は後述の設定ファイルを参照してください。

## Codexによる編集とテスト

| 構成 | 成功回数 | 完了時間中央値 | 検証 |
|---|---:|---:|---|
| Linux単体 | 3/3 | 43.82秒 | clamp.py修正、各回6テスト、テストファイル改変検出あり |
| 2台・CPU8 | 3/3 | 135.78秒 | clamp.py修正、各回6テスト、テストファイル改変検出あり |
| 2台・CPU4 | 3/3 | 135.84秒 | clamp.py修正、各回6テスト、テストファイル改変検出あり |

## GPU・CPUと通信量

| 構成 | Linux CPU平均／最大 | CUDA平均／最大 | Mac GPU全体平均／最大 | Mac llama CPU ps平均 |
|---|---:|---:|---:|---:|
| Linux単体 | 14.98% / 49.01% | 59.11% / 76.00% | 3.74% / 36.00% | 0.00% |
| 2台・CPU8 | 28.28% / 50.12% | 2.33% / 51.00% | 41.01% / 100.00% | 5.54% |
| 2台・CPU4 | 17.08% / 25.29% | 2.08% / 52.00% | 34.36% / 100.00% | 4.46% |

Linux CPUは16論理CPU全体を100%としたプロセスCPU時間の差分。Mac CPUはpsの減衰平均値です。GPU使用率は機器全体の値で、Macの画面描画等も含みます。モデル固有のMetal実行時間とRPCグラフ実行回数はJSONに別記しています。

- Linux単体 NIC通信量: `{"enp5s0": {"rx_mib": 0.0, "tx_mib": 0.0}, "enx84e8cb7ea060": {"rx_mib": 1.4775724411010742, "tx_mib": 2.0002660751342773}}` MiB。NIC全体のカウンタで、SSH推論だけに限定した値ではありません。
- 2台・CPU8 NIC通信量: `{"enp5s0": {"rx_mib": 0.0, "tx_mib": 0.0}, "enx84e8cb7ea060": {"rx_mib": 2644.2503490448, "tx_mib": 3354.595603942871}}` MiB。NIC全体のカウンタで、SSH推論だけに限定した値ではありません。
- 分散のRPC実行回数: `{"graph_compute:device1": 258, "graph_compute:device0": 129, "graph_recompute:device1": 3198, "graph_recompute:device0": 1599}`
- 2台・CPU4 NIC通信量: `{"enp5s0": {"rx_mib": 0.0, "tx_mib": 0.0}, "enx84e8cb7ea060": {"rx_mib": 2705.630756378174, "tx_mib": 3359.421841621399}}` MiB。NIC全体のカウンタで、SSH推論だけに限定した値ではありません。

## 両GPUが計算した証拠

- 最初の実生成で、Mac llama-serverのMetal累積GPU時間が25,177,666から5,507,616,041へ増加。
- 同じ生成中、Linux CUDA（device 0）とCPU（device 1）のグラフ再実行を各252回記録。
- LinuxのCUDA実負荷、Macのプロセス別Metal実行時間、層の配置を同時に照合。GPUメモリ確保だけで成功判定していません。
- Metal GPUキャプチャ: `logs/metal-first-generation.gputrace`（約19 GiB）。通常起動ではキャプチャを無効にします。
- プロセス別の実行記録: `logs/telemetry-distributed-proof-20261226-080638/`。時計差はLinux側が約58ms先行として記録。

## 配置と設定

- 層0〜15: Mac Metal。層16〜26: Linux CUDA。層27〜39: Linux CPU。
- `MTL0` はMac Metal、`RPC0` はLinux CUDA、`RPC1` はLinux CPU。RPC側のデバイス種別表示はCPUもGPU相当として扱うため、Linuxの起動ログと明示指定 `CUDA0,CPU` を照合しています。
- 調整後は出力・最終正規化をMetal、埋め込みをLinux CPUへ配置。モデル本体の重みはMetal約19.75 GiB、CUDA約13.64 GiB、Linux RAM約16.31 GiB。
- 画像プロジェクタはMac CPUで処理。上記の本体重みと別扱いです。
- ソースの基点: `cf11ccf42ac683a251039bb1353d98f52855d5b3`。同一アーカイブのSHA-256: `65998ecf6ef2bba1c6eaa59f275bb3ae1f852abcf1c98754be728fba9603cfcf`。
- 本体と画像用GGUFの両端SHA-256は `state/models-linux.sha256` と `state/models-mac.sha256` に記録し、一致確認済み。
- 現在の配置・コンテキスト・起動引数: `state/distributed.json` と `state/server.json`。

## 起動・停止・再接続

Macで実行します。切り替え前にNanoを使用中のCodexを終了してください。

```bash
/Users/toru/project/llm/start-nano.sh
```

この1コマンドがLinux RPC・SSHトンネル・Macサーバーを起動し、準備完了まで待ちます。起動済みなら再起動せず終了します。Nano専用Codexは別途 `python3 /Users/toru/project/llm/nano-rpc/scripts/codex-nano.py -C /Users/toru/project/llm` で起動します。
以下の管理コマンドはこのnano-rpcディレクトリで実行します。停止: `python3 scripts/control.py stop`。SSH切断・スリープ後の再初期化は、Codexを終了してから `/Users/toru/project/llm/start-nano.sh --restart` を使用します。
失敗時のLinux通常設定への復旧: `python3 scripts/control.py restore --context 500000`、確認: `python3 scripts/control.py health --timeout 600`。復旧もループバックAPI＋SSHトンネルです。
鍵がSSHエージェントから失われた場合は、本人の端末で `ssh-add ~/.ssh/id_ed25519_nano_linux` を実行します。パスフレーズを設定ファイルへ書く必要はありません。

## 保存先と未検証項目

- Mac: このディレクトリの `logs/`、`state/`、専用Codex設定・履歴は `codex-home/`。
- Linux: `/home/toru/project/llm/nano-mac-rpc/logs/`。試験用systemdユーザーサービスは `nano-mac-rpc-rpc.service`、復旧用は `nano-mac-rpc-baseline.service`。
- Nano停止時にCodex本体がエラー終了し、他モデルへ切り替わらないことを確認済み: `state/failclosed-result.json`。
- 専用CodexはResponses API、requires_openai_auth=false、low。認証情報を持ち込まず、外部プラグイン・Web検索・子エージェントを無効化し、OSサンドボックスで外向き接続をループバックに限定。
- MacはWi-Fi。Mac有線接続との比較、実際の32,768トークン連続出力、重い並行ビルド、長時間稼働・実スリープからの復帰は未検証。
- 500,000トークンの分散コンテキストは未検証。比較条件8192と常用条件を混同しないでください。

## 画像入力

- 2台・CPU8 vision_api: A red circle on the left and a blue square on the right. / 24.37秒 / passed=True
- 2台・CPU8 vision_codex: A red circle on the left and a blue square on the right. / 42.35秒 / passed=True
- 2台・CPU4 vision_api: A red circle on the left and a blue square on the right. / 23.98秒 / passed=True
- 2台・CPU4 vision_codex: From left to right: a red circle and a blue square. / 55.92秒 / passed=True

赤い丸と青い四角の小画像、編集用clamp.pyの小課題での確認です。一般の画像理解や大規模リポジトリ編集の精度を保証する試験ではありません。

## 常用設定と復旧の実機確認

- 状態: `complete`。詳細: `state/operational-result.json`。
- Linux通常パラメータへ実際に復旧し、health確認とテキスト生成に成功。コンテキスト実値 `[500224]`（500000指定をパディング）。応答: `READY`。
- Macホストで再起動後: モデル `['nano-local']`、コンテキスト `[65536]`。
- 常用設定でNano Codexのファイル修正と6件のテストが成功。
- 常用設定の画像応答: A red circle on the left and a blue square on the right.

## 単一コマンドの実機確認

- 状態: `complete`。詳細: `state/one-command-result.json`。
- `/tmp` から単一コマンドでRPC・トンネル・Macを実際に再起動: 156.81秒。
- 起動済みでの再実行: 1.13秒。同じMacサーバーPIDを維持。

## 最終稼働点検

- 点検時刻: 2026-12-26T09:16:24.653897+09:00
- Macのllama-server APIは `127.0.0.1:18080`、SSHトンネルは `127.0.0.1:50052`、Linux RPCは `127.0.0.1:50052` で待受。Linuxの8080は停止。
- モデルは `nano-local` のみ、コンテキスト65536。元のLinux起動スクリプト・APIプロキシのSHA-256は作業前と一致。
- Macスワップ: `vm.swapusage: total = 1024.00M  used = 0.12M  free = 1023.88M  (encrypted)`。Linux RPCプロセスのSwapは0 kB。
- Mac SSD空き容量は約60 GiB。約19 GiBのMetal GPUキャプチャを証拠として保持しています。
- 機器詳細は `state/mac-hardware-final.json`、API・待受・LinuxメモリとGPUの詳細は `state/runtime-audit.json`。
