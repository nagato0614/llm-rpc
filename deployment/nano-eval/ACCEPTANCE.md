# Nano 評価基盤の受け入れ記録

2026-12-28の再試験と数値差の分析は [ATTENTION.md](ATTENTION.md) を参照。以下は前回の記録。

2026-12-27。比較起点は nano-rpc-base（cf11ccf42）。着手時のMac、Linux、GitHub mainは ef884dd14。Macの telemetry.py、test-expert-parallel.py と未追跡の analyze-expert-utilization.py は既存作業。Linuxは着手時にclean。常用サーバーを停止せず、専用ポート18080と専用の状態ディレクトリを使用。

## 再実行

Linuxの deployment で次を実行する。Macの ~/project/llm からは設定ファイルの絶対パスをLinux側で指定する。

```sh
./evaluate-nano.sh --self-test
./evaluate-nano.sh --config nano-eval/smoke.json --foreground
./evaluate-nano.sh --config nano-eval/smoke.json --status
./evaluate-nano.sh --config nano-eval/smoke.json --resume
```

自動試験はJSON Linesで試験ID、内容、入力式、期待する検証式、実行結果、時間、失敗理由を出力する。失敗、例外、スキップは非ゼロ。実機は専用設定でL0からL3までを実行。L0の差異があっても後続診断を実施する。各試験の判定を保存し、自己再現性不足の場合は全体をINCONCLUSIVEにする。通常のquickは従来どおり。正式条件と状態遷移は [EVALUATION.md](EVALUATION.md) を参照。

### 次回用コマンド

```sh
./evaluate-nano.sh --mode baseline --profile stable --target all
./evaluate-nano.sh --mode candidate --change prefill --target prefill --config ~/nano-prefill.json
```

候補設定は評価対象のビルドと対応する層再生アダプタを指定する。既存プロファイルであれば --profile B などを使う。--candidates B C D は個別に順次実行し、性能や品質の不合格後も次へ進む。環境異常、中断、排他競合は全体を停止。結果は各runs配下に保存し、statusは最後の候補を表示する。

## 要求との対応

試験名は test_acceptance、test_evaluate、test_lab のメソッド名から test_ を省略した。実測と合成の判定は別に記載する。

|ID|内容|実装・修正|方法・期待結果|結果|
|---|---|---|---|---|
|1|差分と構成|environment.source、nano-profiles.verify|両機とoriginのSHA、作業差分|一致、PASS|
|2|要求対応|本表|実行経路と欠測を記載|部分完了|
|3|単一コマンド|evaluate-nano.sh、evaluate.main、environment.prepare|smoke_plan、explain_is_read_only、実機起動|計画PASS、実機は下記|
|4.0|演算|probe.cpp callback、fixtures、replay、lab.native|実捕捉＋CPU参照とGPUの比較、転送照合|実機は下記。全モデル形状は未検証|
|4.1|層再生|layer_context.inc、layer_cache.inc、lab.layer_result|layer_replay_requires_both_phases_and_every_tap、両フェーズの状態照合|合成PASS。動的分担は未検証|
|4.2|短縮性能・KV|policy.stages、lab.execute、client.snapshot、replay|smoke_plan、snapshot、work、smoke_workload|合成PASS、実機は下記|
|4.3|Teacher Forcingと機能|lab.quality、client.quality、policy.quality_pass|quality_and_reference、quality_limits、sampling_hook|合成PASS。実機の機能問題は未検証|
|4.4|正式条件|policy.plan、evaluate.Session.run_rows|selection、all_stages_and_reports、missing_micro_and_formal_cutoff|合成PASS、正式測定は対象外|
|5.1–3|改善、ノイズ、劣化|policy.compare、promote|all_stages_and_reports、noise_and_long、candidate_gates_are_independent|合成PASS|
|5.4|連続低速|client.stream、累積時刻で比較|windows、slow_windows、6系列で停止位置を確認|PASS|
|5.5–8|品質・長文・指標独立・baseline|Session.run_rows|quality_and_reference、noise_and_long、candidate_gates_are_independent、baseline_continues|合成PASS|
|5.9–11|中央値不能・複数候補・再利用|policy.decision、evaluate.batch、lab.key_for|boundary_and_impossible、batch_cutoff、cache_invalidation_and_resume|合成PASS|
|6|境界値、時間、分位点|policy.decision、quality_pass、trace、client.distribution|thresholds、quality_limits、statistics、stream|合成PASS|
|7|異常と復旧|environment.preflight、client.isolated、Session.sample|preflight_failures、real_loopback_cleanup、invalid_streams_and_prefill_progress、retry_limit、bad_config_and_result|合成PASS。実SSH切断は未検証|
|8|中断・再開・排他|Session.checkpoint、finish、lab.cached|interrupt_resume、cache_invalidation_and_resume、resume|SIGINT後にL0の2件を再利用、PASS。別の合成CLI再開は10件を再利用|
|9|実機|smoke.json、Session.pipeline|専用設定で256/64、1024/128、KV、固定128、TF32|下記|
|10|回帰試験|selftest.run|--self-test、全件成功時だけ0|下記|
|11|再試験|本記録|不具合と再試験を記録|下記|
|12|成果物|本表、EVALUATION.md、報告書生成|JSON・CSV・Markdown|合成PASS|
|13|総合判定|Session.finish|必須項目全件合格|部分完了|

## 不具合と制約

- 30 tok/sの境界で時刻差の丸めにより低速判定が発生。累積時刻と制限時刻を比較し、6系列を再確認。
- 初回実機のL0では3要素のGEMMで出力不一致。捕捉量は約5.1 GiB。短い文脈ではIndexerが起動しない。スモークはQ8とAttentionの実捕捉に限定し、独立演算はCPU参照との照合を追加。正式条件の捕捉比較はバイト一致を維持。初回の不一致の原因と修正を下記に記載。再試験でもQ8に不一致があり、演算単位で記録して後続の診断を継続するよう修正した。
- 自動校正は同じ入力長の独立した新規入力でPrefill・TTFTを比較し、2048生成時は最初の1024区間と全区間を比較する。誤差3%と順位逆転を検査する。比較対象がない指標は既存の校正設定を必要とする。短縮値から正式性能は推定しない。
- 動的分担の学習表は拡張carryの後半に格納される。既存のcheckpointはテンソル全体を退避し復元直後に照合する。学習表のバイト数を記録し、動的構成で欠落していれば検証を失敗させる。動的学習の再実行と出力一致は未確認。
- 共有サーバーのスモークは各試行の前にスロットを消去し、プロセス終了と監視確認後に結果を確定する。独立起動の性能評価と混在しない。専用ディレクトリの記録は正式評価に使わない。L3は試行ごとに独立起動する。

キャプチャの原因調査では、Q8の入力から独立に積和を計算した値と保存された出力の差が大きかった。GGMLのスケジューラは ask を複数ノード先まで呼び出すため、入力の生成前に読んでいた。診断フェーズでは全ノードで実行を区切り、次の入力を読む前に先行演算を完了させる。

再生側では ggml_graph_add_node だけでは CUDA が要求する COMPUTE フラグが付かず、出力がゼロになっていた。ggml_build_forward_expand に変更し、単一要素の次元に限りストライド差を許容。Top-K は GGML の仕様に従い、順序に依存せず行ごとの選択集合を照合する。独立演算の初回診断では16件中13件一致。Prefill Attention の数値差とTop-Kの順序差が残った。

## 試験一覧

Linuxの回帰試験は48件合格（6.60秒）。Macはループバック待受を環境が拒否し、通信試験のスキップを検出して非ゼロ終了。MacのC++17構文確認は合格。Linuxでの合成Prefill候補B・Cは各19項目で終了コード0。両方の結果を独立して出力した。

|試験群|合格した試験ID|
|---|---|
|test_acceptance.Acceptance|bad_config_and_result、telemetry_ready、learning_state_record、smoke_isolates_teacher_forcing、calibration_requests、noise_at_decode_gate、restore_prefix、batch_cutoff、binary_and_initial_state_identity、cuda_and_startup_failures、interrupt_resume、measured_calibration、prefill_promotion、preflight_failures、quality_limits、retry_limit、smoke_plan、smoke_workload、statistics、thresholds、windows|
|test_evaluate.Evaluation|all_stages_and_reports、baseline_continues、boundary_and_impossible、cache_invalidation_and_resume、candidate_gates_are_independent、explain_is_read_only、invalid_streams_and_prefill_progress、layer_replay_requires_both_phases_and_every_tap、missing_micro_and_formal_cutoff、noise_and_long、quality_and_reference、quick_runs_layer_replay_without_l0_capture、quick_stage_limit、real_loopback_cleanup、slow_windows|
|test_lab.Tests|critical、data、gate、overlap、pipeline、quality、resume、sampling_hook、selection、snapshot、stream、work|

## 実機結果

初回と2回目はL0でINVALID。1回目のGEMM、2回目のQ8で再生時に出力不一致。失敗した試行と各レポートは専用ルート内に保持した。

3回目はAttentionの単一要素次元でストライドの相違がありINVALID。次の試行は共有サーバーでのサンプラー制御修正のため、準備中にSIGINTで中断し、INTERRUPTEDとサービス終了を確認した。ソース変更後は新規試行として開始した。

5回目のL0は実モデルQ8（両フェーズ）とDecode Attentionの3演算がバイト一致。独立演算は16件中15件が一致し、Prefill Attentionの要素771でGPU 0.694955、CPU 0.6951338649、独立したFP64の計算 0.6951339836。許容値 0.0001 × (1 + |CPU|) を超えたためFAIL。L1はAで代表6層の両フェーズと各25点の照合がPASS。

5回目は1024入力の同一ID再送でKV再利用条件に届かずINVALID。既存のbaseline.pyの手順を再利用し、末尾34 IDを新規入力として残す。復元した接頭辞は全数再利用を要求し、入力合計は1024のまま維持する。256入力64生成の最初の試行でサーバーログは3289.00 msと1944.46 ms、クライアントは3.289003秒と1.944464秒、E2Eは5.234245秒。生成速度は63区間で32.399674 tok/s。

6回目はL1とL2の全13項目を確認。1024入力の復元は990 IDの再利用と34 IDの再処理を3回確認。中央値は復元33.2575 tok/s、新規32.5544 tok/s。256入力の新規は32.4204 tok/s。固定2ターン128生成は8.9476秒。共有プロセスでのL3は256入力の平均KL 0.004810、1024入力は0.003395で基準の再現性不足。スロット消去だけではMoEの状態を初期化できないため、L3を試行ごとに独立起動するよう変更した。

|入力/生成|新規Decode tok/s|Prefill tok/s|Cold TTFT 秒|Warm TTFT 秒|E2E 秒|
|---|---:|---:|---:|---:|---:|
|256/64|32.4204|71.6233|3.5748|0.4788|5.2853|
|1024/128|32.5544|88.3400|11.5923|0.4703|16.2780|

6回目の各3試行の中央値。PrefillとTTFTは1生成、Warmは追加34 ID。総合判定はINCONCLUSIVE（22）。専用サーバー、GPUプロセス、systemdの終了を確認した。今回の短縮計測には正式性能の合否を付けない。

7回目の品質限定試験では、短いデータ準備がテレメトリの初回書き込みより早く終わってINVALIDとなった。監視開始後、初回サンプルの確定を待ってから計測やデータ準備を開始するよう修正した。

8回目は --config nano-eval/smoke.json --target quality を実行。659.75秒。L1は合格。L3は256入力32生成で32位置、1024入力32生成で5位置を比較した。独立起動で両方とも基準自己比較、候補自己比較、基準対候補の平均KL、P99 KL、NLL差が0、Top1一致率100%。基準・候補とも同じAを使用した。L0のPrefill Attention差は再現し、終了コード10（FAILED）。GPUプロセスと専用systemdユニットの終了を確認。

## 最終判定

部分完了。上記の独立演算の不一致は未解決。CPUとFP64の参照値が一致しており、差異の原因はCUDA側の精度経路をさらに調べる必要がある。許容値は維持した。全モデル形状のL0、動的分担の実機再生、独自ビルドの層アダプタ、機能問題、実SSH切断、全指標の自動校正は未検証または未完了。L2の全項目とL3の独立起動は別の実機実行で検証した。最終版での全段階一括合格は未確認。正式評価・本測定・推論最適化は実施していない。
