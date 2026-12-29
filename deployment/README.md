# Nano deployment sources

This directory versions the scripts, presets, test client, and reports created for the existing two-machine Nano runtime. These are deployment source copies, not a second llama.cpp checkout and not a standalone installation. Models, generated settings and authentication, caches, logs, build outputs, and process state are not included.

The source repository lives at the runtime's `src-cache/` directory:

```text
Mac:   /Users/toru/project/llm/nano-rpc/src-cache
Linux: /home/toru/project/llm/nano-mac-rpc/src-cache
```

The existing runtime scripts run from the sibling `scripts/` directory outside this Git checkout. They retain paths and assumptions for these two machines; a fresh installation needs its own model files, SSH setup, and build environment. See `OPERATIONS.md` for those existing runtime operations.

The consolidated experiment report is [RESULT.md](../RESULT.md) at the repository root. Earlier detailed reports are retained here as historical records.

[Nano-Short v1](Nano-Short/README.md) を自由生成32問の短期回帰試験として登録しました。[初回比較と基準](Nano-Short/RESULTS.md)

[Nano評価の単一コマンド](nano-eval/EVALUATION.md) は評価専用サーバーと独立した保存先を使います。

For Linux-only inference, run `~/project/llm/start-nano-fast.sh` on Linux or launch Codex on the Mac with `~/project/llm/start-codex-nano.sh`. The Mac launcher starts the Linux service over SSH. See [Nano decode performance](DECODE-PERFORMANCE.md) for installation, measurements and usage.

## 生成速度のモニター

### Linuxのファンをセッション中だけ100%にする

Macの `./start-codex-nano.sh --memory off` は既定で、保存済みメモリーの読み込みと新しい会話からのメモリー生成を無効にする。`--memory on` で両方を有効にする。指定はその起動だけに適用し、会話履歴の保存は継続する。

Macで `~/project/llm/start-codex-nano.sh --fans on` を実行する。`--fans off` または省略時はファンを操作しない。Codexの引数はその後に渡せる。ONのセッションが複数あれば、最後の終了時に開始前の自動制御または手動設定に戻す。LinuxのヘルパーはSSHの標準入力が閉じたときに復元する。強制電源断・ヘルパーの強制終了後に保存状態が残っていれば次のON起動時に復元を試みる。

対象はNVMLから制御できるNVIDIAファンと、Linux hwmonに `pwmN` と `pwmN_enable` が公開されている系統。起動時にそれぞれの数を表示する。このX570 AORUS ELITEでは確認時点でGPUが1基、マザーボードのPWMが0系統だった。ケース・CPUファンまで操作するには対応する制御端子がLinuxに公開されている必要がある。現在の対象はLinuxのチェックアウトで `deployment/scripts/nano-full-fans.py --probe` を実行すると確認できる。

初回のみLinuxで管理者が次を実行する。Pythonヘルパーはroot所有の場所に配置する。更新時にも同じ `install` を実行する。

```bash
cd ~/project/llm/nano-mac-rpc/src-cache
sudo install -o root -g root -m 0755 deployment/scripts/nano-full-fans.py /usr/local/sbin/nano-full-fans
/usr/sbin/visudo -cf deployment/configs/nano-full-fans.sudoers && sudo install -o root -g root -m 0440 deployment/configs/nano-full-fans.sudoers /etc/sudoers.d/nano-full-fans
```

このsudoers設定でSSHユーザー `toru` に許可するのは、引数なしでのヘルパー実行のみ。

### グラフを表示する

Mac・Linuxのどちらでも `~/project/llm` から `./nano-token-graph.sh` で連続表示、`./nano-token-graph.sh --once` で1回表示する。Macでは既存のNano用SSH鍵でLinux側の同じスクリプトを実行する。CPU・GPU・RAM・VRAMはLinuxの値。監視を終えるにはCtrl+Cを押す。

`./start-codex-nano.sh --stop` でLinuxのNanoを停止する。使用中のセッションや推論がある場合は停止を拒否する。

グラフは稼働中の構成キー（A、B、D）と生成秒、ms/tokenを表示する。完了時はサーバーの eval time と出力数から算出し、生成中は n_gen と tg から推定する。切替時は監視集計を初期化する。

高速版は `nano-fast.service` のジャーナルを読み、旧版だけが起動している場合は従来のログを読む。表示中の情報源は見出しに示される。旧ログを指定するには両機とも `./nano-token-graph.sh --log logs/nano-service.log` を使う。Macからの相対パスはLinuxの `~/project/llm` を基準に解決する。高速版の入力は、切り捨てのない通常生成のスロット解放時のトークン数から、最後の1個を除く出力数を引いて求める。再利用は入力と新規評価数の差。対応する解放行がない場合や、コンテキストの切り捨て・投機生成でこの計算が使えない場合は「—」を表示する。高速版の初トークンは、サーバーの入力処理開始から最初のトークンをサンプリングするまでの実測秒数（通信・キュー待ちを除く）。

共通の原本は `deployment/nano-token-graph.sh`。フォークを更新した後、両機の `src-cache/` から次を実行して作業ディレクトリの入口を同期する。

```bash
install -m 0755 deployment/nano-token-graph.sh ~/project/llm/nano-token-graph.sh
```

## Codex の会話ログ

Macの `~/project/llm` で、高速版 `start-codex-nano.sh` の会話を確認できる。CodexがMacの `${CODEX_HOME:-~/.codex}/sessions/` に保存した `lan_llm` の `nano-local` ターンを読む。ツール呼び出しと結果も表示する。

```bash
./codex-nano-chat-log.sh --latest        # 最後に更新された会話を先頭から表示
./codex-nano-chat-log.sh                 # 端末で新着を監視。Ctrl+Cで終了
./codex-nano-chat-log.sh --list          # 保存済みセッションのID一覧
./codex-nano-chat-log.sh --show ID       # IDまたは一意な先頭部分で会話を表示
./codex-nano-chat-log.sh --follow --output-only
```

新着はCodexが各項目をセッションに書き込んだ時点で表示する。LinuxのAPIプロキシの記録をMacから開くには `./codex-nano-chat-log.sh --proxy --list` のように先頭に `--proxy` を付ける。Linuxでの既定は従来どおりプロキシのログ。共通スクリプトを更新したら、両機の `src-cache/` で次を実行する。

```bash
install -m 0755 deployment/codex-nano-chat-log.sh ~/project/llm/codex-nano-chat-log.sh
```

## Share source

On the Mac, commit completed changes and push `main` to `origin`. On either machine, first inspect local changes and then pull:

```bash
git status --short
git pull --ff-only origin main
git diff nano-rpc-base..main --stat
```

The Linux fetch uses the public HTTPS source repository and does not require copying the Mac's GitHub credentials or SSH private key.

## Apply deployment updates

Pulling updates the versioned sources only. With the current working directory at the runtime's `src-cache/`, preview copies before applying them:

```bash
rsync -an deployment/scripts/ ../scripts/
rsync -an deployment/configs/ ../configs/
rsync -an deployment/tests/ ../tests/
```

After reviewing the preview, remove `n` to apply the copies. Do not use `--delete`, copy model data, or overwrite `state/` and `codex-home/`. Selecting a preset and restarting inference are separate explicit operations. `deployment/start-nano.sh` is the Mac launcher intended for the runtime's parent project directory, not for execution inside this snapshot directory.

To retain runtime-side edits made outside the checkout, copy the corresponding changed source files back into `deployment/` before committing. Do not copy `__pycache__/` or generated files. The repository's `AGENTS.md` records this workflow for future tasks.

## Rebuild

After stopping inference and applying reviewed script updates, use the existing runtime script `scripts/build-mac-cache.sh` on the Mac and `build-linux-cache.sh` on Linux. Both build from this checkout and use separate `build-*-rpc-cache` directories. A Git pull alone does not rebuild or restart either host.

`patches/` contains the original patch snapshots and their hashes for reproducibility. For current cumulative changes, use Git against `nano-rpc-base`; those historical patches are not automatically regenerated by a pull.

### Response budget for Codex Nano

When starting a new nano-fast service, start-codex-nano.sh passes NANO_PREDICT=128000 through start-nano-fast.sh to the server's --predict option. This is a per-response default. An explicit API request limit takes precedence. An already running service keeps its launch arguments until a guarded stop and the next start. Standalone linux-baseline.sh retains its 32768 fallback.

## Stable Nano MXFP4 • 2026-12-30

The Linux default is **L2M1**, the unmodified single-bank Layerwise Prefill build with FS and MTP-1. Use `./start-codex-nano.sh` as usual. Batch is 8192, ubatch 32. The dedicated runtime is `profiles/L2M1` and the prompt cache ends in `-L2M1`. The FSM1 files and cache remain available.

The user selected this profile after the [Nano-Short comparison](Nano-Short/results/l2-b8192/README.md). Teacher Forcing still fails. Short prompts can be slower than FSM1. The original Nano-Short v1 registry pins FSM1 and the previous launcher hashes. Its live preflight will reject this changed deployment. Use the saved run for offline comparison.

For installation on the existing Linux host, stage the updated nano-profiles.py and nano-profiles.json alongside the verified profiles/F runtime and Nano-Short e2f8b3eb libraries. Run `python3 nano-profiles.py install L2M1` once. The installer copies and checks the executable, libraries and table so serving is independent of the evaluation directory. Install scripts/linux-baseline.sh under nano-mac-rpc, place the profile script and manifest beside start-nano-fast.sh while idle, and run `python3 nano-profiles.py verify L2M1`. Check the live profile with `./start-codex-nano.sh --status` after starting. To roll back, set only `stable` to `FSM1` in the Linux manifest and start normally after sessions end.

## Previous stable Nano MXFP4 • 2026-12-29

The previous Linux profile was **FSM1** (FS with a one-token MTP draft).
Start normally on the Mac with `./start-codex-nano.sh`. Leave `NANO_READ_RUN`
unset. The private evaluation aliases and the normal fastest (D) and legacy
(A) profiles retain their prior meanings.

FSM1 uses the existing verified profiles/F runtime, Fiddler table, FS environment,
534528 context, q8_0 KV, 5120 MiB MoE cache, batch 256, ubatch 32 and 8 threads.
Draft experts and token embeddings are on CPU. The draft has q8_0 KV, 8 threads
and a maximum speculative length of one. Its dedicated prompt cache ends in
`-FSM1`. The former FS cache remains intact.

For a machine with working FS, place the pinned
[Q3Kout-Q2Kexp draft](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/cbb77b6a5145d6a31ec83287959a80e77e0c676d/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf)
in ~/project/llm/models/ with its original filename. Verify against the draft
SHA-256 in nano-profiles.json. With the service idle, install scripts/linux-baseline.sh
in ~/project/llm/nano-mac-rpc/, then nano-profiles.py and finally nano-profiles.json
beside the Linux start-nano-fast.sh. The manifest selects the default.
Use `python3 nano-profiles.py verify FSM1` on Linux, then
`./start-codex-nano.sh --check` and `./start-codex-nano.sh --status` on Mac.
Check profile=FSM1, verified MTP-1, and the loaded runtime. A missing or mismatched
draft must fail validation. To roll back, set only the manifest's stable key to
FS and start normally once sessions have ended.

Selection was requested following the [fixed-input evaluation](nano-eval/MTP-FS.md)
and the long-read comparison. MTP-1 reached 55.11 tok/s median in fixed 8192/512
and 47.54 tok/s weighted Decode across development tasks. All three tasks ended
naturally. Application tests passed 385 of 390, with five failures in the
generated lighthouse game's save handling. This is not a 390/390 qualification.
