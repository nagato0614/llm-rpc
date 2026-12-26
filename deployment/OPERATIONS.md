# Nano: Macホスト＋Linux CUDA・CPU

Macのllama-serverが推論を制御し、MetalとLinuxのRTX A4000が同じモデルの計算を担当します。GPUに載せない本体の重みはLinux RAM・CPUへ配置します。画像プロジェクタはMac CPUです。

## 普段の起動

Macのターミナルで、次の1コマンドを実行します。作業ディレクトリは問いません。

```bash
/Users/toru/project/llm/start-nano.sh
```

LinuxのCUDA＋CPU RPC、SSHトンネル、MacのMetal推論サーバーを起動し、APIの準備完了まで待ちます。既に起動済みなら再起動しません。SSH認証・ホスト鍵・Linuxビルドを先に確認し、既存のLinux通常サービスが動作中なら二重ロードを避けてエラーにします。設定は `state/distributed.json`、専用Codex設定は `codex-home/` です。

起動処理は独立プロセスで動くため、ターミナルを閉じたりCtrl-Cを押しても続行します。進行状況は表示される `logs/startup-日時.log` と `state/startup.json` に保存します。2回同時に起動すると、後からの実行はエラーになります。

Nano専用Codexを使う場合は、起動完了後に次を実行します。

```bash
python3 /Users/toru/project/llm/nano-rpc/scripts/codex-nano.py -C /Users/toru/project/llm
```

起動が失敗した場合、独立した起動ガードがLinux単体の通常パラメータへ復旧します。GPU確保だけでは成功判定せず、統合結果は [RESULT.md](../RESULT.md)（[GitHub版](https://github.com/nagato0614/llm-rpc/blob/main/RESULT.md)）、初期試験の詳細は `RESULTS.md` を参照してください。

常用候補はコンテキスト65536、既定出力上限32768（`--predict`）、Linux RPCのCPU 4スレッドです。両GPUの計算参加は確認できましたが、速度はLinux単体より低下しています。比較用のCPU 8スレッド設定も `configs/mac-host-cpu8.json` に保存しています。設定変更は利用中のCodexを終了してから行ってください。自動ログイン起動は登録しておらず、このコマンドで必要時に起動します。

## 停止・再接続・復旧

```bash
python3 /Users/toru/project/llm/nano-rpc/scripts/control.py stop
```

Wi-Fi切断やMacのスリープでRPCが切れた場合は、Codexを終了してから次を実行します。処理中のリクエストを検出した場合は停止せずエラーにします。SSHトンネルだけの再接続では、失われたモデルバッファは復元できません。

```bash
/Users/toru/project/llm/start-nano.sh --restart
```

Linux単体へ戻す場合:

```bash
python3 /Users/toru/project/llm/nano-rpc/scripts/control.py restore --context 500000
python3 /Users/toru/project/llm/nano-rpc/scripts/control.py health --timeout 600
```

復旧先は元の8スレッド、MoEキャッシュ4096 MiB、CPU-share 0.5、low、出力上限32768、画像CPUのパラメータです。APIはループバック限定、MacからはSSH経由の `127.0.0.1:18080` です。元の起動スクリプトやビルドは変更していません。作業開始時、元の通常サービスは停止していたため、復旧サービスは別名 `nano-mac-rpc-baseline.service` としています。

SSH鍵がエージェントから消えた場合は、本人の端末で次を実行してください。パスフレーズを設定ファイルへ書く必要はありません。

```bash
ssh-add ~/.ssh/id_ed25519_nano_linux
```

## 接続とログ

- Mac API: `127.0.0.1:18080`。Linux RPC: `127.0.0.1:50052`。PC間は専用鍵と厳格なホスト鍵確認を使うSSHトンネルのみです。
- Macのログ: `logs/`。プロセスID・起動引数・モデルSHA-256・設定: `state/`。
- Linuxのログ: `/home/toru/project/llm/nano-mac-rpc/logs/`。
- Linux RPCサービス: `nano-mac-rpc-rpc.service`。
- Mac本体のモデルファイル: `models/`。両GGUFのSHA-256は両端で照合済みです。
- GPU計算の証拠: プロセス別Metal実行時間、CUDA使用率、RPCグラフ実行回数、層配置、および `logs/metal-first-generation.gputrace`。

## MoEキャッシュ対応の試験

RPC経由のMoEキャッシュを局所修正版に実装し、10 GiBで試験しました。生成は約3.6 tok/sで、キャッシュなし修正版の約9.5 tok/sを下回り、CPU使用量も増えました。キャッシュ制御がMac側に残るためです。常用設定には速いキャッシュなし修正版を選びます。[測定結果と制約](CACHE-RESULTS.md)を参照してください。

キャッシュ有効版を試す場合はNano Codexを終了し、次を実行します。この試験用設定のコンテキストは8192です。

```bash
cp /Users/toru/project/llm/nano-rpc/configs/mac-host-cache-trial.json /Users/toru/project/llm/nano-rpc/state/distributed.json
/Users/toru/project/llm/start-nano.sh --restart
```

常用の修正版へ戻す場合は、上のコピー元を `configs/mac-host-cache-selected.json` に変更します。構築前の配置・ビルドへ戻す設定は `configs/mac-host-before-cache.json` です。

元の `src/` とビルドは残し、修正版は `src-cache/` と `build-*-rpc-cache/` を使います。差分は `patches/rpc-moe-cache-v2.patch`、両端のファイルハッシュは対応するJSONです。RPCプロトコルは局所版14で、元の12や初版13と混用しません。再ビルドはサーバーを停止してからMacで `bash scripts/build-mac-cache.sh`、Linuxで `/home/toru/project/llm/nano-mac-rpc/build-linux-cache.sh` を実行します。

## llama.cppとの差分をGitで確認する

修正版の `src-cache/` は、llama.cpp由来の独立したGit cloneです。共有先は [nagato0614/llm-rpc](https://github.com/nagato0614/llm-rpc) です。元の履歴とMITライセンスを保持し、READMEとFORK.mdで派生元を明記しています。GitHub上は通常リポジトリとして作られたもので、fork networkの登録ではありません。

- 元コミット: `cf11ccf42ac683a251039bb1353d98f52855d5b3`
- 比較用タグ: `nano-rpc-base`
- 共有ブランチ: `main`
- `origin`: `https://github.com/nagato0614/llm-rpc.git`
- `upstream`: `https://github.com/ggml-org/llama.cpp.git`

Macでは次で確認できます。

```bash
cd /Users/toru/project/llm/nano-rpc/src-cache
git status --short
git diff --stat nano-rpc-base..main
git diff nano-rpc-base..main -- src/llama-moe-cache.cpp
```

上流履歴は取得済みで、基点には13,563件の祖先コミットがあります。今後コミットを追加した後も、`git diff nano-rpc-base..main` で基点からの累積差分を確認できます。今回の機能修正は `f69413ac761ef4c74b8b41502e548ea2efca98d5` です。

Linuxの共有cloneは `/home/toru/project/llm/nano-mac-rpc/src-cache` です。ローカル変更がないことを確認し、`git pull --ff-only origin main` で更新します。通常サービスで使うLinuxの元リポジトリには変更を加えません。

今後のコード・ドキュメント・運用ツールの作業は、完了時にこのforkへコミットしてpushします。ルールはcloneの `AGENTS.md` とワークスペースの `AGENTS.md` に記録しています。

運用スクリプト・設定・テスト・レポートの版管理用コピーはclone内の `deployment/` に保存します。実際の `scripts/`、`configs/`、ビルド、モデル、状態ファイルはcloneの外にあるため、pullだけでは稼働内容は更新されません。適用方法は `src-cache/deployment/README.md` を参照してください。モデル・認証情報・ログ・キャッシュはGitへ追加しません。

## Nano専用Codex

必ず `scripts/codex-nano.py` で起動します。モデルは `nano-local` だけで、Responses API、認証不要、推論強度lowです。既存のCodex設定や認証情報は持ち込みません。プロバイダー切り替えオプションを拒否し、外部プラグイン・Web検索・子エージェントを無効にしています。Nano停止時にCodex本体がエラー終了することも確認済みです。

OS側のサンドボックスで、Codexとそのツールの外向き通信をループバック、書き込み先をこのワークスペースと一時ディレクトリへ限定します。macOSはサンドボックスの二重適用を拒否するため、Codex内部のサンドボックスは無効化し、外側のOS制限を適用しています。Linux管理用の起動・復旧スクリプトは、Codexの外のターミナルで実行します。

設定のコンテキストを変更したら `python3 scripts/configure-codex.py` で専用カタログも更新します。既存の通常Codex設定は保持しているため、この会話や他の既存セッションの推論先を変更するものではありません。

## 独立した検証・再ビルド

### 固定エキスパート並列版の試験

[EXPERT-PARALLEL.md](EXPERT-PARALLEL.md)の1層限定・追加メモリ・未達条件を確認してください。既定設定には採用していません。Macはこのforkの最新ソースで`build-metal-rpc-cache`を再ビルドし、runtimeの`scripts/`と`configs/`に対応するdeploymentコピーを適用します。Linuxの既存RPC14バイナリを使い、wire形式は変更しません。

既存のAPIとLinuxサービスに処理中の仕事がないことを確認し、管理下のNanoを停止した状態からruntimeルートで実行します。低水準の`control.py`を使うため、通常の`start-nano.sh`のbusy確認を通る手順ではありません。無関係なサービスは停止しません。

```bash
cd /Users/toru/project/llm/nano-rpc
python3 -c 'from pathlib import Path; p=Path("state/expert-parallel-mode.new"); p.write_text("verify\n"); p.replace("state/expert-parallel-mode")'
python3 scripts/control.py rpc-start
python3 scripts/control.py distributed-start --config configs/mac-host-expert-parallel-trial.json
python3 scripts/control.py health --timeout 600
python3 scripts/test-expert-parallel.py short-verify --mode verify --runs 1 --tokens 32
```

この起動は`state/distributed.json`を上書きしません。`rpc-start`はその既定ファイルのRPCバイナリ・CPUスレッド設定を読むため、今回のRPC14・CPU4であることを先に確認します。異なるプロトコルのRPCへ接続しません。modeファイルを`parallel`へ変更すると参照計算が無効になりますが、試験中のAPI slotがidleのときだけ原子的に変更してください。

Nano Codexを試す場合は、試験contextに合わせ`python3 scripts/configure-codex.py --context 8192`を実行し、既存の`scripts/codex-nano.py`を使います。試験後は`python3 scripts/control.py stop`で停止し、`python3 scripts/configure-codex.py`で専用カタログを既定ファイルのcontextへ戻します。通常運用を再開するときは既存の`start-nano.sh`を使います。試験で遅かった構成を通常設定にコピーしません。

```bash
python3 scripts/control.py health --timeout 3
bash scripts/build-mac.sh
bash scripts/transfer-models.sh
```

モデル転送は途中から再開し、両端のSHA-256を照合します。Linuxの別ビルドは `/home/toru/project/llm/nano-mac-rpc/build-linux.sh`、ビルド用ユーザーサービスは `nano-mac-rpc-build.service` です。

`switch-to-distributed.py`、`run-distributed-checks.py` と `control.py` は推論を必要とせず単独で動きます。Nano自身を停止する切り替えは、Nano Codexのターン内では実行しないでください。

比較は同じコンテキスト、入力、生成上限、seed、プロンプトキャッシュ上限で実施しています。比較条件と常用条件を混同せず、実測値・未検証点は `RESULTS.md` を参照してください。
