# Nano fixed-expert parallel pilot

This is an opt-in implementation for one MoE layer of the provided NemoChonk Nano MXFP4 model. It keeps expert ownership fixed and uses separate backend graphs and buffers for Mac Metal, Linux CUDA, and Linux CPU. It does not implement the earlier Linux block/cache proposal or automatic placement optimization.

今回の実装に対応する[シーケンス図](../docs/nano-plan/expert-parallel-sequence.md)では、白の連続ライフライン、非同期の3担当起動、`future.get()`による同期待ちを明示しています。

## Implemented scope

- The trial targets layer 3. Expert IDs 0-127 run on Metal, 128-255 on CUDA, and 256-511 on Linux CPU. Each expert's complete up/down matrices remain together.
- The router and latent input projection run once on the Mac, from the layer's pre-attention shortcut. The main graph then continues its independent attention/recurrent and shared-expert branch while the fixed-bank jobs run.
- Each bank receives the latent input once per ubatch. A backend-local gather associates tokens with selected expert occurrences. The pilot returns individual expert outputs and merges them in original top-k order, using the globally computed coefficients. RMS normalization, latent up projection and hyper-connection update stay in the original model graph after the merge.
- The configured ubatch limit is at most 128. Larger ubatches use the original path. The original weights and other layers remain available; this pilot does not yet reorganize the complete model.
- Static bank copies add approximately 408 MiB Metal, 408 MiB CUDA and 816 MiB Linux RAM to the original placement. Copies happen at initialization, not during token generation. This is a validation layout, not a memory-optimized deployment.
- Intermediate tensors use a graph allocator that reuses dead temporary storage. Each bank retains at most three batched graph shapes and at most sixteen shapes in total. Batched occurrence counts above sixteen are rounded up to a multiple of 32 for graph reuse; padding refers to a valid bank expert/token and its outputs are discarded before merging.
- Arbitrary models, MTP, external expert scales, Hadamard-folded expert weights, LoRA and MoE caching are not supported by this pilot. Invalid requested configurations fail rather than silently switching models.

No environment flag means the original execution path. The RPC wire protocol remains the existing local protocol 14.

## Trial settings and controls

`configs/mac-host-expert-parallel-trial.json` is the tracked copy of the runtime preset. The existing default `state/distributed.json` is a separate runtime file. The trial uses context 8192, ubatch 128, one API slot and the loopback RPC endpoint `127.0.0.1:50052` through the existing pinned LAN SSH tunnel.

| Environment variable | Meaning |
|---|---|
| `LLAMA_NANO_EXPERT_LAYER` | Opt in and select one trunk MoE layer |
| `LLAMA_NANO_EXPERT_METAL` / `LLAMA_NANO_EXPERT_CUDA` | Fixed counts from the beginning of the expert ID range; the remainder runs on Linux CPU |
| `LLAMA_NANO_EXPERT_MAX_TOKENS` | Maximum ubatch handled by the pilot, 1-128; default 1 |
| `LLAMA_NANO_EXPERT_SERIAL` | Fixed serial comparison mode when no control file is configured |
| `LLAMA_NANO_EXPERT_VERIFY` | Compare merged expert output against an unsplit Metal bank using identical inputs |
| `LLAMA_NANO_EXPERT_CONTROL_FILE` | Optional benchmark-only mode file containing `verify`, `parallel` or `serial` |
| `GGML_METAL_TRACE_TIMESTAMPS` | Set to 1 to record actual Metal command-buffer intervals without adding a GPU wait |

The mode file changes execution order and reference checking only; it never changes expert placement. Change it atomically while the API slot is idle. A missing or invalid configured mode file is an error. The serial mode runs the same bank graphs and routing but waits before continuing the main model branch.

Verification checks finite outputs and compares against the full original bank. Acceptance uses RMS error <= `1e-5 + 0.02 * reference_RMS` and maximum absolute error <= `1e-5 + 0.05 * reference_max`. Absolute tolerance is needed for the near-zero inputs used by startup/state probes. These checks are limited numerical fixtures, not a general model-accuracy claim.

## Validation tools

Run from the existing runtime root, with the provided Nano already started using the matching trial preset:

```bash
python3 scripts/test-expert-parallel.py short-verify --mode verify --runs 1 --tokens 128
python3 scripts/test-expert-parallel.py long-verify --mode verify --runs 1 --tokens 128 --long
python3 -m unittest discover -s tests -p test_expert_overlap.py -v
```

The test client refuses an API that exposes anything except `nano-local`, saves responses under `logs/`, and checks request completion, finite outputs and complete expert ownership. For timing, use `serial` and `parallel` with verification disabled, warm both modes and alternate their order. Compare identical token counts and placement. Instrumented and historical benchmark numbers are different conditions.

`measure-expert-clock.py` measures a bounded Mac-minus-Linux `CLOCK_MONOTONIC` offset through pinned SSH. On macOS, Python's default `monotonic_ns()` uses a different clock domain from ggml's `clock_gettime(CLOCK_MONOTONIC)`; the tool uses the latter explicitly. Collect probes around the measured workload and do not suspend either host.

`analyze-expert-overlap.py` reads a local Nsight Systems SQLite export and the Metal/device trace. It uses Nsight's session `systemClockNs` to map CUDA kernel timestamps, restricts kernels to the matching request's CUDA worker interval, and retains clock uncertainty. Central overlap alone is insufficient evidence. For each pair it checks the least intersection at either clock-offset bound. Metal command-buffer execution spans can contain gaps between individual GPU operations; they are not utilization percentages.

The profile database, command traces, responses, clock probes and mode file are runtime state and must not be committed. Reports of actual results belong in the consolidated result documents. See [plan.md](../plan.md) for the broader design and [OPERATIONS.md](OPERATIONS.md) for startup and recovery.

## 実機試験の結果（2026-12-26）

提供済みNanoのみを使い、Mac M2 Pro 32 GB、Linux RTX A4000 16 GiB／Ryzen 7 3700X、既存のLAN SSHトンネルで測定した。対象は層3だけで、他の層は既存配置のまま。context8192、ubatch128、temperature0、seed42、reasoning low、API slot1。配置の自動変更や重みの入れ替えは行っていない。

### 数値と容量

- 7954入力／32出力の長文試験で、95回の分割合成結果を、同じ入力・選択ID・係数の未分割Metal参照と比較して全件通過した。最大relative L2 errorは0.00708498968（約0.71%）。この試験の対象は正規化前の合成latentであり、全層logits一致や一般精度を保証する試験ではない。
- 初期の128-token版は異なるグラフ形状ごとの中間領域蓄積でCUDAメモリ不足になった。graph allocatorの一時領域再利用、形状数の上限、選択件数のパディングを追加した版で同じ長文が完走した。試験時のCUDA空きは約300 MiBにすぎず、全層への複製追加や大きいcontextの安全余裕はない。
- 続くCodex試験中の一点確認では、Mac全体のswap使用が約2.7 GiB、memory freeが11%。Linux全体はswap約4.8 GiB、RPCプロセス自身のVmSwapは0 kBだった。ホスト全体の値には他のプロセスも含まれるため試験コードだけの増加量とは断定しないが、メモリ圧迫なしとは扱わない。snapshotはruntimeの`logs/expert-parallel-memory-snapshot.json`に保存する。
- 短文の未分割参照比較も通過した。後述の直列／並列3ペアでは、APIのmessageとusageが各ペアで一致した。数値比較とは別の確認である。

### 同時実行の証拠と限界

Nsight SystemsのCUDA kernel区間とMetal command-bufferのGPUStartTime／GPUEndTimeを照合した。Mac／Linux間の`CLOCK_MONOTONIC`はSSH往復で試験前・途中・後に較正し、約2042.46 usの時計誤差を残して評価した。試験中のoffsetがこれらの較正区間の包絡内にあること、ホストがsleepや時計ジャンプをしないことを前提とする。

- 長文の対応する94区間中17区間で、誤差を見込んでもMac主グラフとLinux CUDA担当エキスパートのGPU実行区間に重複があった。すべて128-token prefill。最大の区間ペアの重複下限は419.49 usで、全重複時間の合計ではない。
- この重複はMacのAttention／共有経路側とCUDA選択エキスパート側であり、**Mac担当とCUDA担当の選択エキスパート同士の重複は0件**だった。固定担当への分配と各GPUでの演算は確認したが、選択演算同士の同時実行という合格条件は未達。
- 先行した1-token試験は15回の数値確認を通過したものの、GPU重複は確認できなかった。今回decodeでの同時稼働達成とは扱わない。
- Metalの区間はコマンドバッファの開始から終了までで、内部の空隙を含み得る。GPU使用率や個々のMetal kernelの占有率を示すものではない。

### 同じ固定配置の直列／並列比較

同じロード済みモデルでbenchmark modeだけを変更し、両modeを32出力でwarmupした後、40入力／128出力、prompt cache利用0、各3回を交互順で実行した。参照計算は無効。Metal時刻ログとNsight起動下という計測条件は共通で、配置は変えていない。

| 回 | 直列 生成tok/s | 並列 生成tok/s |
|---|---:|---:|
| 1 | 7.0916 | 7.2959 |
| 2 | 4.7026 | 7.4905 |
| 3 | 7.0733 | 7.4045 |
| 中央値 | 7.0733 | 7.4045 |

完了秒は直列20.3214／29.9299／21.1892、並列20.5622／19.3721／19.5357。中央値は直列21.1892秒、並列19.5357秒。各ペアの出力とtoken数は一致した。3回のみで、直列2回目には遅い観測もあるため、安定した高速化率の推定とはしない。

既存RPC14・キャッシュ無効版の保存済み約9.4 tok/sとは配置・計測条件が異なる。この試験で既存版やLinux単体を上回ったとは言えない。既定設定は変更せず、実験presetとして保持する。長文の正式3組比較、cold/reuse比較、CPU秒・通信バイトの対応比較、全層展開、取消・通信断・長時間運転は未完了。

### Nano Codexと画像

専用のNano-only Codex launcherで`clamp.py`修正課題を1回実行し、203.53秒で正常終了した。テストファイルは変更されず、制御側で独立に再実行した6件のunittestも全件通過。専用context8192、Responses API、low、外向き通信はloopbackのみ、外部推論・子エージェントなし。1回の小課題の成功であり、過去の常用構成より編集時間が改善したという結果ではない。

API画像入力も1回確認した。赤い丸が左、青い四角が右の既存fixtureについて、`A red circle on the left and a blue square on the right.`と回答した。一般画像の精度試験ではない。

### 既定経路と終了状態

同じ新しいMacバイナリで並列機能の環境変数を使わず、既存のcontext65536・RPC14・MoE無効設定を起動した。約138.68秒でhealthがokになり、APIが`nano-local`だけを公開すること、16トークン生成、並列経路のログがないことを確認した。終了後はMac API・SSH tunnel・Linux RPCを停止し、専用Codexカタログもcontext65536へ戻した。既定の`state/distributed.json`は試験前バックアップとbyte単位で一致している。Nano停止後の専用launcherは接続エラーで終了し、外部モデルへfallbackしないことも再確認した。

主なruntime証跡（Git対象外）:

```text
logs/expert-batch-long-fixed-20261226-132119/summary.json
logs/expert-batch-long-fixed-20261226-132119/expert-trace.log
logs/nano-expert-batch-fixed-profile.sqlite
logs/expert-overlap-batch-fixed.json
logs/expert-clock-1798258879212826000.json
logs/expert-clock-1798259067936848000.json
logs/expert-clock-1798259127896262000.json
state/expert-parallel-comparison.json
logs/codex-edit-expert-parallel-20261226-133013/summary.json
logs/vision-expert-parallel.json
state/expert-default-regression.json
state/expert-parallel-build.json
```
