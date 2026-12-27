# Linux 単体と Mac 分散の Nano 生成速度

500,000入力で40 tok/sを目指した追加検証と実行条件は [40 tok/s の検証記録](DECODE-40.md) にまとめた。

## 高速サーバーとMac側のCodexを使う

Linuxで `~/project/llm/start-nano-fast.sh` を実行すると、systemdユーザーサービス `nano-fast.service` が起動する。初回はモデルのロードを待つ。準備完了後に端末を閉じてもサービスは稼働する。再実行すると起動済みのサービスの準備状態を確認する。

Macでは、操作したいプロジェクトで `~/project/llm/start-codex-nano.sh` を実行する。MacのランチャーからもSSHでLinuxの高速サーバーを起動できる。Codexのファイル編集とコマンド実行はMac側。推論は各セッション専用のSSHトンネル経由でLinuxの `127.0.0.1:8080` に送られる。終了するとそのトンネルを閉じる。

```bash
# Macで対話を開始
~/project/llm/start-codex-nano.sh -C ~/project/my-app

# Macで接続先のモデルIDを表示
~/project/llm/start-codex-nano.sh --list-models

# Linuxでログを表示、または明示的にサービスを停止
journalctl --user -u nano-fast.service -f
~/project/llm/start-nano-fast.sh --stop
```

サーバーは選択行数の上限を伝える版、コンテキスト534,528、1スロット、dio、MoEキャッシュ5,120 MiB、CPU分担50%、ubatch 32、8スレッド。モデルは提供済みのMXFP4版、KVはq8_0、画像プロジェクタはCPUを使用する。実配備したバイナリで250,032入力・1,024生成の動作確認は30.84 tok/s（1回）で、6項目の機能検査に合格した。測定や別サーバーがGPUまたは8080番を使用中なら起動コマンドが使用中の情報を表示する。該当ジョブの終了後に起動できる。

### 高速版の再ビルド

Linuxの配備先は `~/project/llm/nano-mac-rpc/fast-runtime/bin`。既に配備済みの環境ではビルド操作は不要。作り直すときは高速サーバーを停止し、次をLinuxで実行する。提供済みのCUDA版ggmlも実行ファイルと一緒に配置する。

```bash
set -e
cd ~/project/llm/nano-mac-rpc
cmake_bin="$HOME/project/llm/.tools/cmake-3.31.8-linux-x86_64/bin/cmake"
"$cmake_bin" --install ../llama.cpp/build-cuda/ggml --prefix "$PWD/build-fast-ggml"
"$cmake_bin" -S src-cache -B build-fast-server -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_USE_SYSTEM_GGML=ON -DCMAKE_PREFIX_PATH="$PWD/build-fast-ggml" \
    -DGGML_CUDA=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
"$cmake_bin" --build build-fast-server --target llama-server -j 2
mkdir -p fast-runtime/bin
cp -a build-fast-server/bin/. fast-runtime/bin/
cp -a build-fast-ggml/lib/libggml*.so* fast-runtime/bin/
install -m 0644 src-cache/deployment/scripts/linux-baseline.sh .
install -m 0644 src-cache/deployment/nano-profiles.{py,json} ..
install -m 0755 src-cache/deployment/scripts/start-nano-fast.sh ../start-nano-fast.sh
```

## 50万入力の評価

正式な判定対象は、同じモデルに実入力500,000トークンを渡し、1リクエストで16,384または32,768トークンを生成したときの全生成区間の平均速度。各条件3回の中央値で30 tok/s以上を確認する。2026-12-26 17:15 JST時点では正式測定の完了数は両条件とも0。短文での34.46 tok/sは予備測定値。

GGUFで確認した学習コンテキスト長は1,048,576。通常の起動設定500,000では実スロットが500,224となり、50万入力と32,768出力の合計532,768を収容できない。専用評価では実スロット534,528を1つ確保した。モデル本体、画像プロジェクタ、K/Vのq8_0、Flash Attentionを維持した。

入力は固定版 `cf11ccf42ac683a251039bb1353d98f52855d5b3` のローカルソースを当該モデルでトークン化し、質問と合わせて50万個のIDに調整した。HTTPにはID配列をそのまま送る。入力ファイル `prompt.u32le` のSHA-256は `382cb2b9b83511a516afd9f82e352c4f6eae1f08fd637ea3b07bc46731b3d531`。16,384トークンの予備入力を197.55秒で処理し（36トークン再利用）、同数のスロット状態を保存した。正式測定では各回とも再利用0件を要求する。

### 100,032入力時の比較

同じ100,000トークンを保存した状態（887,723,616 bytes）を毎回復元し、残り32トークンを入力、1,024トークンを生成した。各構成で128トークンのウォームアップ後に3回測定。全構成ともモデル本体・KV精度・コンテキスト容量・CPU割合・MoEキャッシュが同じ。TTFTと総時間はスロット復元後のリクエストについて計測した。

| CUDAの注意計算 | 各回のdecode (tok/s) | 中央値 | TTFT中央値 (秒) | 総時間中央値 (秒) | VRAM最大 (MiB) |
|---|---|---:|---:|---:|---:|
| 既存実装 | 25.86 / 25.69 / 25.65 | 25.69 | 0.508 | 40.35 | 14250 |
| 選択行数の上限を既存のFlash Attentionに渡す | 32.46 / 32.33 / 31.94 | 32.33 | 0.517 | 32.16 | 14215 |
| decodeで選択行を直接参照する | 32.55 / 32.17 / 32.22 | 32.22 | 0.488 | 32.27 | 14208 |

モデルは全履歴のキーを採点し、各クエリで最大2,048行を選択する。既存実装は選択結果のマスクを生成するが、CUDAに選択行数の上限を伝えていなかった。この値を渡すと既存の疎な注意計算カーネルを選択できる。直接参照する試験では同一選択集合の行IDを明示した。いずれも過去のKVは全件保持する。上限を伝える変更で既存実装から25.8%改善した。

3構成とも、別検査で入力冒頭の識別子を正しく回答してEOSで終了した。固定入力直後の最尤トークンが一致し、短文の算術・JSON・画像・関数呼び出し・Responses API・モデルIDをすべて確認した。この時点で50万入力に対する持続性能と品質は未確定。Linux上の測定ディレクトリは `~/project/llm/nano-mac-rpc/logs/long-context-500k-1640`。

### 再現方法

Linux上でloopbackの8080番を使う。次の例は短文で選定した初期候補を起動する。ランタイムスクリプトを `deployment/scripts/` と同期し、提供済みモデルと既存CUDAビルドを配置した環境で実行する。

```bash
cd ~/project/llm/nano-mac-rpc/src-cache/deployment
export NANO_CTX=534528 NANO_LOAD_MODE=dio NANO_MOE_CACHE_MIB=5120
export NANO_MOE_CPU_SHARE=0.5 NANO_UBATCH=32 NANO_THREADS=8
export NANO_PROMPT_CACHE_DIR="$HOME/project/llm/nano-mac-rpc/cache/long-534528"
bash scripts/linux-baseline.sh
```

別のシェルで同じ `deployment/` から実行する。各試行は固有ディレクトリに保存され、既存の記録がある場合はエラーになる。GPU/RAM/CPUの記録には別シェルで `python3 scripts/telemetry.py --seconds 172800 --output "$RUN/telemetry.jsonl"` を使い、終了後にサンプラーを止める。

```bash
set -e
RUN=$(mktemp -d "$HOME/nano-500k.XXXXXXXX")
python3 scripts/benchmark-long.py "$RUN" prepare "$HOME/project/llm/llama.cpp"
python3 scripts/benchmark-long.py "$RUN" run warmup --input 40 --output 128
for repeat in 1 2 3; do
    python3 scripts/benchmark-long.py "$RUN" run "standard-cold-$repeat" --output 16384
    python3 scripts/benchmark-long.py "$RUN" run "high-cold-$repeat" --output 32768
done
python3 scripts/benchmark-long.py "$RUN" summarize > "$RUN/summary.json"
```

各試行の `result.json` に入力・出力件数、停止理由、prefill・decode・TTFT・総時間を、`windows.jsonl` に1,024トークンごとの速度を残す。最初の窓は初回サンプル後の1,023区間を数える。サーバーが複数トークンをまとめて通知した窓では補間の有無を記録する。形式試験はEOSを抑制し、生成数を揃える。内容の整合性、自然終了、画像・ツール対応は別の検査で評価する。集計に `--telemetry "$RUN/telemetry.jsonl"` を加えると生成区間と全処理区間の資源利用も取得できる。

### 長時間エージェントの既存実績

同日のコーディング課題（影踏み）のLinux実行は67応答、累計104,184生成トークン、decode時間で加重した平均23.97 tok/s、ツール実行・再推論を含む経過4,596秒（76分36秒）。単一応答の最大入力は119,317、最大出力は21,507で、別々の応答の値。Macを含む以前の実行は51応答、17.54 tok/sで中断が含まれる。集計元はLinuxの `~/project/llm/logs/kagefumi-20261226-CJQwQL/comparison.md`。

## 短文の予備測定条件

2026-12-26 に提供済みの NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf を使用した。モデル本体は 53,382,640,032 bytes、画像プロジェクタは 1,827,190,752 bytes。Linux の llama.cpp は `cf11ccf42ac683a251039bb1353d98f52855d5b3` の Release CUDA ビルド。Linux は Ryzen 7 3700X（8物理コア、16論理CPU、1 NUMA ノード）、RAM 62.74 GiB、RTX A4000 16,376 MiB。ディスプレイと VRAM を共有する。

短文試験は1スロットの Chat Completions で区間マージのコード作成を依頼した。入力40トークン、生成128トークン、temperature 0、seed 42、reasoning effort low、Flash Attention 有効、KV は K/V とも q8_0。各設定を専用プロセスで起動し、同じプロンプトで1回ウォームアップ後、連続3回を採用した。毎回プロンプトキャッシュのヒットが0であること、128トークンを生成したこと、SSE が正常に終了したことを照合した。MoE キャッシュは同一プロセス内で保持する。

decode はサーバーが返す `timings.predicted_per_second`。TTFT はリクエスト開始から最初の空でない reasoning または回答のチャンクまでを Linux 内のクライアントで計測した。初回のモデルロード時間は含まない。CPU はリクエスト全体のプロセス CPU 秒／経過秒、RAM はリクエスト完了時のプロセス RSS、GPU は 300 ms 間隔のデバイス全体のサンプルを使う。GPU 使用率には prefill と画面描画も入る。生成結果のハッシュには reasoning と回答の両方を含む。

## 短文による候補選定

| コンテキスト / load-mode / MoE MiB / CPU割合 / ubatch | decode 3回 (tok/s) | 中央値 | TTFT (秒) | CPUコア相当 | GPU平均 (%) | VRAM最大 (MiB) | RSS最大 (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| 500000 / auto / 4096 / 0.50 / 128 | 25.61 / 25.79 / 26.01 | 25.79 | 1.10 | 6.73 | 62.6 | 13885 | 51.74 |
| 500000 / auto / 5632 / 0.75 / 32 | 31.67 / 31.20 / 31.86 | 31.67 | 1.10 | 6.70 | 63.3 | 14438 | 51.87 |
| 同上、6スレッドを CPU 0–7 に固定 | 32.04 / 30.85 / 32.19 | 32.04 | 1.17 | 5.13 | 62.9 | 14440 | 51.87 |
| 500000 / auto / 6656 / 0.75 / 32 | 32.75 / 32.66 / 33.41 | 32.75 | 1.06 | 6.67 | 66.3 | 15458 | 51.87 |
| 500000 / dio / 5120 / 0 / 32 | 31.48 / 31.68 / 31.68 | 31.68 | 0.82 | 1.00 | 97.8 | 13981 | 48.33 |
| 500000 / dio / 5120 / 0.50 / 32 | 34.46 / 34.44 / 34.48 | 34.46 | 0.74 | 7.26 | 87.5 | 13989 | 48.65 |
| 8192 / auto / 4096 / 0.50 / 128 | 25.73 / 25.63 / 26.30 | 25.73 | 1.11 | 6.74 | 63.8 | 10646 | 51.58 |
| 8192 / auto / 8704 / 0.50 / 128 | 32.91 / 34.00 / 33.93 | 33.93 | 0.86 | 6.71 | 72.2 | 15250 | 51.58 |

短文で最速だった dio・5 GiB・CPU 50% を長文試験の初期設定に選んだ。dio はロード時に direct I/O を使い、46,512 MiB のホスト重みを CUDA_Host に配置する。ログでは28層が8トークン以下の ubatch で GPU グラフ内のキャッシュ照合を使用した。CPU 0% と50%の小バッチ累計アップロード量は 169,393.31 / 89,112.94 MiB、ヒット率は 64.51 / 62.67%。短文の生成は速くなる一方、モデルの読み込みと固定するホストメモリは運用コストとなる。

500000・ubatch 128・MoE 6144 MiB の auto は、CPU割合0.50、0.75、1.00、4スレッド、および ngram-simple を試した。最初の応答後に CUDA Graph の確保が VRAM 不足で失敗し、正式な中央値を得られなかった。同サイズの dio は CPU 0% で prefill 用1,561 MiB、CPU 50% で cuBLAS の初期化に失敗した。初回だけ記録できた構成は採用しない。0–7 CPU固定・6スレッドの試験は2条件を同時変更しており、アフィニティ単独の効果は分離していない。

元の4 GiB設定を新しいプロセスで再検証した短文中央値は26.33 tok/s。算術、区間マージ、画像、ツール呼び出し、Responses API、モデルIDの6項目が通った。temperature 0 でも同じ基準構成の短文3回の出力ハッシュは異なった。128生成には reasoning が含まれる。短文の速度だけで長文の品質・速度を判定しない。

## Mac と2台構成

M2 Pro は CPU 12コア、GPU 19コア、物理メモリ32 GiB。本体49.72 GiBと画像用1.70 GiBだけで約51.42 GiBに達する。全常駐にはさらに KV、計算バッファ、OS の領域が必要であり、実際の最小搭載容量は未測定。メモリ不足のため Mac 単体の全常駐ベンチは除外した。

同日に完了した2台構成の実機測定では、コンテキスト8,192、同一短文40入力／128生成、ウォームアップ後3回で次の結果となった。Linux 単体の既存8,192条件は24.99 tok/s。2台試験は Mac の Metal と Linux の CUDA・CPU の間に loopback RPC と SSH トンネルを使用する。

| 2台の構成 | decode 中央値 (tok/s) | Linux NIC 受信／送信 (MiB/依頼、中央値) |
|---|---:|---:|
| 元の静的層配置、RPC14 | 8.99 | 10.36 / 63.02 |
| 同じ1層を固定エキスパート分割、直列 | 6.98 | 12.79 / 49.28 |
| 同じ固定エキスパート分割、並列 | 7.25 | 12.90 / 53.65 |

通信量は各リクエストの両端に近い Linux NIC カウンタの差で、SSH と背景通信を含む概算。別途 Linux→Mac の LAN ping 8回は平均4.03 ms（3.82–4.26 ms）。この RTT は個々の RPC の実行時間ではなく、生成時間のうち通信だけが占める秒数は分離できていない。Linux 単体では推論グラフの PC 間転送は0。分散は単一応答の速度を優先する構成から外した。以前の RPC14 キャッシュなしは別の測定で約9.4 tok/s、10 GiB キャッシュありは約3.6 tok/sだった。詳細は [2台構成の測定](CACHE-RESULTS.md)。
