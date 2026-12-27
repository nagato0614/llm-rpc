# Nano 単一コマンド評価

2026-12-27。新しい入口は evaluate-nano.sh。Macの ~/project/llm またはLinuxの同じディレクトリで実行する。Macの --help、--self-test、--explain、--dry-run はローカル。その他は既存のLinuxホストと鍵でSSH接続し、Linux側の nano-mac-rpc/src-cache/deployment を使用する。--config のパスは実行側で解決する。Linuxの実測は systemd --user の nano-evaluate に投入し、端末切断後も継続する。--foreground は同期実行。ユーザーのsystemdがログアウト後も稼働する設定を前提とする。

[受け入れ試験と実機手順](ACCEPTANCE.md) を参照。

## 起動例

```sh
./evaluate-nano.sh --help
./evaluate-nano.sh --self-test
./evaluate-nano.sh --explain --mode candidate --profile fastest --target decode
./evaluate-nano.sh --dry-run
./evaluate-nano.sh --mode quick --through L2 --target decode --profile stable
./evaluate-nano.sh --mock
./evaluate-nano.sh --status
./evaluate-nano.sh --resume
./evaluate-nano.sh --mode baseline --profile B --target all
./evaluate-nano.sh --mode candidate --profile fastest --target decode --change long --config ~/nano-candidate.json
./evaluate-nano.sh --mode full --profile B --target e2e
```

--explain は選択した条件の試験一覧、制約、移行条件を日本語で表示する。実行状態は変更しない。Macではローカルの設定を参照する。

quick の --through L1 は層再生まで、--through L2 は短縮試験まで実行する。どちらも品質判定を保留し、--resume は元の終了段階を引き継ぐ。

引数なしは evaluation.json の quick、stable、all。実モデルを使用する。実測の前に --explain で対象を確認できる。試験用設定を変更した場合は --status、--resume にも同じ --config を付ける。合成試験の状態は --mock --status で確認する。

## 設定

evaluation.json は基準設定。--config は同じキーの部分上書き、CLIはモード、対象、プロファイル、変更種別を上書きする。常用プロファイルの対応は ../nano-profiles.json から読む。stable はB、legacy はA、fastest はD。Aは常用の5120 MiB/32。Bは同容量でShared先行・CPU融合。Cは6656 MiB/16。DはCにIndexerと連続KVマスクを加えた。Aを対照とし、選択した構成を比較する。Dは品質基準外の研究用。profile_overrides は既存定義を追加で拡張する。例の候補はDと同じバイナリで容量とubatchを変更する。

```json
{
  "candidate": "X",
  "profile_overrides": {"X": {"base":"D","cache":5120,"ubatch":16}},
  "change": "long",
  "build": {"source":"/home/toru/project/llm/nano-mac-rpc/candidate-source","jobs":4,"options":[]},
  "layer_adapter": null,
  "calibration": {},
  "prepare_500k": false
}
```

build を省略すると検証済みの既存バイナリを使う。指定時は候補だけを専用のCMakeビルド先で構築する。コミット、作業差分、追跡外ファイル、引数を識別子に含め、同じ構成ではCMakeの差分ビルドを利用する。機能の追加はこの評価基盤の対象外。候補ソースのABIは評価基盤のヘッダーと一致させる。既存配備のライブラリはハッシュを照合した上で参照する。評価で常用プロファイルを変更しない。

|設定|意味|
|---|---|
|mode|quick は256の小規模確認、baseline は250Kまで、candidate は段階判定、full は正式条件を明示選択|
|through|quickの終了段階。nullは通常のL3まで。L1、L2、L3を指定可能|
|target|decode、prefill、ttft、e2e、workload、quality、all|
|change|kernel、decode、prefill、cache、sampling、long。long は100K以上を評価|
|model、sha256、vocab、archive|固定モデル、モデルハッシュ、語彙、既存入力ID。GGUFとMXFP4のファイル名、SHA-256を検査|
|root、port|専用作業ディレクトリとloopbackポート。既定は ~/.local/state/nano-eval、18080|
|cmake、build、profile_overrides|コンパイラとビルド先、候補のバイナリ構成|
|timeout、retry|起動、応答、ビルド、プローブの制限と一時的な通信失敗の再試行数|
|minimum_ram_kib、minimum_gpu_free_mib、free_gib|空きRAM、VRAM、ディスクの最低値|
|swap_kib、swap_intervals|連続するSwapFree減少の判定幅と回数|
|warmup、repeats|ウォームアップ40/128、各3回。繰返しは3以上の奇数|
|lengths、short_counts、quality_counts、work_counts、decode_counts|入力長、短縮生成数、固定列位置数の元になる生成数、累計生成数、正式生成数|
|prepare_missing、prepare_500k|保存状態の自動作成。500Kは別途許可が必要|
|goals、quality、cutoff|性能目標、品質閾値、停止条件|
|calibration|指標ごとの短縮値・通常値の組を2構成以上。例は {"decode":[[短縮A,通常A],[短縮B,通常B]]}。実数を入れる|
|diagnostics、tool_check、layer_adapter|別計測の診断、Responses APIのツール検査、独立層再生アダプタ|

## 制御

```mermaid
flowchart TD
  A[設定とソース確認] --> B[排他・環境検査]
  B --> C[ビルド・入力生成・成果物照合]
  C --> D[L0 演算・L1 層状態]
  D --> E[L2 指標ごとの比較]
  E --> F[L3 自己比較・A比較・機能検査]
  F --> G{正式評価を許可}
  G -->|対象別の条件を満たす| H[L4 正式測定]
  G -->|未達または証拠不足| I[未実施理由を記録]
  H --> J[集計・停止・復旧]
  I --> J
  B -->|異常| J
  C -->|異常| J
  D -->|異常| J
  E -->|異常| J
  F -->|異常| J
```

L0は既存probeでQ8、MXFP4、GEMV、GEMM、Attention、Indexer、Top-K、MoE、転送の独立演算を検査する。未捕捉の種類は欠測。通常のquickはL0を省略し、L1と256入力のL2・L3を実行する。smoke.json は実モデルの捕捉と独立演算の両方を実行する。

### L1 層再生

A～Dの既存ビルドを使う場合は layer_build.py が評価用ディレクトリの layer-builds に診断専用の libllama.so.1 を作る。元の fork-bound-src と fork-bound-build のソース、コンパイル設定、オブジェクトを使用する。B～Dでは overlap-libs のモデルとMoEを使い、Dはさらに mask/trial.o をリンクする。GGMLは対象プロファイルのライブラリを使用する。ビルド入力と生成物のSHA-256は manifest.json に記録する。任意の候補ビルドは対応する layer_adapter がなければ判定保留とする。

probe は16,384コンテキスト、16トークン単位の診断条件で入力を処理する。quickは256入力、その他は8192入力。末尾16トークンのPrefillと、末尾IDをもう一度与える1トークンのDecodeで、それぞれ通常グラフを実行する直前に状態を退避する。KVと再帰状態は llama_state_seq API で復元する。固定分担のMoEはLRU、CRF、スロット表、CPU割当、分担の繰越を復元し、入れ替わったスロットは元のExpert重みで再充填する。拡張carryの学習表も復元し、バイト数を記録する。動的構成の実モデル検証は未完了。借用中のキャッシュは対象外。

各層を個別に構築して順番に実行する。代表6層（4、8、17、22、30、32）には通常グラフから取得した直前のActivationを入力する。層出力、Expert選択、スロット割当、取得できた追加テンソルと最終シーケンス状態をバイト単位で照合する。結果の rows は同期待ちを含む層別実行時間（μs）、steps は照合結果、cache は復元したグループ数と再充填数。欠測は判定保留、差異は失敗。診断用の時間はL2の速度に含めない。

L2は各対照と候補をABBAABの順で別プロセスとして起動。256は新規入力、長いDecodeでは末尾34 IDを除く接頭辞を保存・復元し、再利用数が接頭辞長に一致することを確認する。Prefillは新規処理。Warm TTFTは履歴を入れてから34追加。状態は構成と入力IDのハッシュを照合する。KVだけでCRFやdynamicの履歴を復元できるとは仮定しない。既存の baseline-27 は独立した測定系列として保管する。条件が一致しない旧結果を新しい試行キャッシュに転用しない。

L3のTeacher Forcingは、Aの再現性、候補の再現性、Aとの比較の順。256入力は128位置、8K以上は8位置おきと最終位置。固定ID、全語彙FP32、温度0、seed 42を用いる。平均KL≤0.001、P99≤0.01、Top1≥0.99、平均NLL差≤0.01。基準の不一致は判定保留。検索、算術、JSON、コード、エージェントの出力とResponses APIのツール引数を検証する。外部ツールは実行しない。

## 打切り条件

|条件|処理|
|---|---|
|OOM、CUDA異常、サーバー終了、欠測、NaN・Inf、想定外の再利用、切捨て、生成数不一致|INVALID。試験プロセスを終了し、失敗記録を保持|
|無応答、進捗停止|通信タイムアウトまたはPrefill進捗が更新されない場合に停止。進捗がある限り長さで停止しない|
|通信の一時障害|独立した試行単位で上限付き再試行。固定列は最初からやり直す|
|baseline|性能目標未達や品質不合格でも後続の必要な計測を継続。500KとL4は保留|
|candidate|各系列の中央値差が両系列の最大範囲以下なら改善未確定。明確な劣化は該当系列だけ停止。longは8Kで停止しない|
|Decode|1024生成の2区間が連続で30 tok/s未満の場合に停止。30ちょうどは継続|
|L4|残りの試行が全て合格でも中央値が目標未達なら打切り。3回なら2回未達|
|品質違反|正式評価を停止。品質と性能の判定を別に記録|
|校正|短縮値の最大相対誤差3%以内、明確な順位逆転なし。同じ条件の短縮値と長い区間を比較。比較できない指標では設定値を検証し、欠測なら正式移行を保留|

candidate のDecode移行は500Kの状態復元後2048生成の中央値40 tok/s以上とノイズを超える改善が必要。Prefill、TTFT、E2E、workloadは各指標で改善幅がノイズを超えることを確認する。full は短縮改善による選別を省略し、演算・層・品質ゲートを維持する。正式合否は絶対値で判定する。

|正式条件|目標|
|---|---|
|500K/16384、500K/32768 Decode|各40 tok/s以上|
|500K Prefill、Cold TTFT、Warm TTFT＋34|250 tok/s以上、2100秒以内、1秒以内|
|Cold E2E 256/512、8192/2048、100K/16384|15、90、840秒以内|
|Cold E2E 250K/16384、500K/16384、500K/32768、100K/100K|1440、2520、2940、3000秒以内|
|固定列100000生成|初回と追加Prefill込み、2400秒以内。モデルロードや外部通信・ツール待ちは除外|

## 状態と復旧

```mermaid
stateDiagram-v2
  [*] --> PENDING
  PENDING --> RUNNING
  PENDING --> SKIPPED
  RUNNING --> PASSED
  RUNNING --> FAILED
  RUNNING --> CUTOFF
  RUNNING --> INVALID
  RUNNING --> INTERRUPTED
  RUNNING --> INCONCLUSIVE
  INTERRUPTED --> PENDING: resume
  INVALID --> PENDING: repair and retry
```

status.json は最新状態、runs/識別子/state.json は試験別状態。試行結果は results/ に原子的に確定。失敗や中断の attempt- ディレクトリは調査用に残す。モデル、構成、コード、入力、試行番号、履歴条件の一致を確認し、確定済み結果を読み直す。変更時は新規実行。途中の生成は再開せず、実行中の試行だけをやり直す。ETAは完了項目平均からの推定。進捗、各回の結果、カットオフ理由、未計測を記録する。

停止は Linux で systemctl --user stop nano-evaluate。待受とGPUの重複を確認し、評価自身が起動したプロセスだけを終了する。常用サービス、別セッション、別ジョブは停止しない。異常時は journalctl --user -u nano-evaluate と専用作業先の failure.txt、server.log を確認。元のデータを保護し、破損した試行のディレクトリを別名に退避してから --resume。システム設定変更は不要。

終了コードは0 正常、10 性能未達、11 品質不合格、12 カットオフ、20 環境または計測異常、21 中断、22 判定保留、23 排他競合。非同期では投入成功が0で、終了結果は --status の exit に記録する。

## 出力・検証範囲

report.json は設定、入力とビルドの識別子、試行別データ、判断と欠測を保存。report.csv は指標別の中央値・範囲・目標差、report.md は結果表と品質比較。GPU温度、クロック、使用率、VRAM、CPU使用率、RAM、スワップ、取得可能なPCIeを収集。詳細カルテは diagnostics で独立したフック計測を行う。対応するカウンターを持つ場合のみMoEヒット率・分担・待機時間を集計。GPUとCPUの区間を単純加算しない。通常測定と異なるフック測定は別扱い。数値からの理論上限は処理時間を完全に削減できると仮定した上限。

初回のモック検証でモックの全段階54項目、再開時282件の試行参照の再利用を確認。モックでは小規模のHTTPと合成ロジットを使い、長文と性能値は合成する。L0の全形状、L3・L4、外部アダプタ、常用サービスとの同時利用は未検証。Macの実行環境はSSHとループバック待受を拒否したため、Macでの実行はdry-runと構文確認まで。以前のC 100Kは保持し、Dの進行中の試行は INTERRUPTED として隔離した。

### Linuxでの256入力確認

2026-12-27のRTX A4000で、Linuxの単体試験27件を確認。quickの --through L2 指定と --resume はモックでも確認した。実機のL1は入力IDを固定し、同一プロファイル内の通常グラフと層再生を比較した。

|構成|Prefillの一致数|Decodeの一致数|再充填スロット数（Prefill / Decode）|
|---|---:|---:|---:|
|A|25/25|25/25|788 / 65|
|B|25/25|25/25|788 / 65|

両構成とも、代表層の出力・Expert ID・スロット割当と、直前の層出力、最終シーケンス状態が一致した。再実行時の結果再利用も確認した。C・Dと任意の候補ビルドの実機再生は未検証。

当時の単一コマンドの quick / stable / decode / --through L2 は終了コード0。Aを両側に指定し、同じ試行の結果を再利用した。3回とも新規256入力、256生成、KV再利用0。ウォームアップは40入力・128生成。以下は動作確認値で、正式評価や異なる構成の優劣を示すものではない。

|実機試行|Decode tok/s|Prefill tok/s|TTFT 秒|E2E 秒|
|---|---:|---:|---:|---:|
|1|32.672|77.844|3.289|11.094|
|2|31.514|77.707|3.295|11.387|
|3|32.647|77.047|3.323|11.134|
|中央値|32.647|77.707|3.295|11.134|

L0はquickで省略、L1とL2は合格、L3とL4は保留。JSON、CSV、Markdownの出力と試験サーバーの終了を確認。Linuxの結果は ~/project/llm/nano-mac-rpc/baseline-27/quick-results に保存した。
