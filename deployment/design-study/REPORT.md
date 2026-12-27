# Mistral 5 Nano 推論設計調査

2026-12-27 / Ryzen 7 3700X、RTX A4000、RAM 62.74 GiB / 既存ソースと保存済みデータの読み取りのみ

## 結論と設計判断

**次の実装候補は Shortcut MoE の早期発行です。** まず同じ入力・同じ分担で、CPUと転送をAttentionまたは再帰処理の前に開始できる時間を測ります。NemoChonkの選択ExpertはAttention前の状態から計算でき、現在のキャッシュ経路ではその独立性を使い切っていません。次にCPUの活性化と再量子化をまとめ、GPUの合流に間に合うCPU処理量を増やします。CPUの高速化が見えた時点で分担制御を再評価します。

**50万入力の40 tok/sは、CPU待ちの除去だけでは説明できません。** 過去の別構成 combined は500,000入力・2,048生成で28.37 tok/s、35.25 ms/token。目標は25.00 ms/tokenで、差は10.25 msです。同じ構成の250Kは34.03 tok/s、29.39 ms/token。250K→500Kの差5.86 msは原因未特定です。8Kのtrial2で見えたCPU待ちは1.60〜1.82 ms/token。入力長も構成も異なるので、これを500Kの節約量には使いません。50万の本番目標に向けては長文側の時間増加の特定を並行して優先します。

本稿の「実測」は既存ログの値またはその再集計、「再生」は保存済みRouter IDを使ったオフライン計算、「推定」は条件付きの計算、「提案」は未実装の設計です。常用サーバー、モデル、既存ソースには変更を加えていません。

## 調査対象と証拠

| 対象 | 照合結果 |
|---|---|
| main | Mac・Linuxの `c06d79ba9dbb6851355e18d0a978440fd8659237`。固定比較元 `nano-rpc-base` は `cf11ccf42ac683a251039bb1353d98f52855d5b3` |
| 使用モデル | `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`。実験名のMistral 5 Nanoに対応する実装は `src/models/nemochonk.cpp` |
| 試験環境 | Linuxの `~/project/llm/nano-mac-rpc/logs/moe-screen-dec27`。バイナリは `../../fast-runtime/bin/llama-server`、選択したライブラリは `trial2` を優先 |
| 基準実験 | 1スロット、8スレッド、batch 256、ubatch 16、FA有効、K/VともQ8_0、`--cpu-moe --no-repack --moe-cache-mib 6656 --moe-cache-cpu-share .5`。試験で8K自然生成の中央値34.27 tok/s |
| 試験用変更 | `trial2/libllama.so.1` と `trial2/libggml-cuda.so.1` のみ差し替え。CPUは `fast-runtime/bin/libggml-cpu.so.1`。固定診断も同じtrial2で環境変数を切り替えた |
| トレース | `route8k/routing.mct` は別実行、5,120 MiB・ubatch 32・固定50%。Mac側の同名データとSHA-256一致。動的割当のログとは分けて扱う |

[SHA-256一覧](evidence/SHA256SUMS.txt) · [前回評価](../ZEN2-DECODE.md) · [長文実測](../DECODE-40.md)

### 実ソースとバイナリの対応

[mainとの差分全文](trial2-vs-main.patch) はLinuxに残った実ソースとmainを直接比較したものです。main上で `git apply --check` が通りました。これは調査用の差分で、単独でのビルドを想定していません。実際のビルドでは追加ヘッダーを2つの翻訳単位と同じ試験ディレクトリから読み、既存のオブジェクトを再リンクしています。差分はヘッダーを `ggml/src/ggml-cuda/` に置く表現です。

- [trial2/internal-ops.cu](trial2/internal-ops.cu.txt) · [trial2/llama-moe-cache.cpp](trial2/llama-moe-cache.cpp.txt) · [nano-balance.h](trial2/nano-balance.h.txt) · [build.py](trial2/build.py.txt) · [test-policy.cpp](trial2/test-policy.cpp.txt) は保存されていたソースの複製です。主要4ファイルのSHA-256を照合しました。
- `build.py:8–43,49,93` は `../long-context-500k-1640/fork-bound-build` のlibllamaと `~/project/llm/llama.cpp/build-cuda` のCUDAオブジェクトを使います。C++の入力は `../depth40-p0rnwsv5/counterlib/llama-moe-cache.cpp`、CUDAの入力はビルド元の `ggml/src/ggml-cuda/internal-ops.cu`。カウンター追加も差分に含めました。
- Linuxのビルド元 `llama.cpp` は固定タグと同一のHEADです。確認したCPUの `ggml-cpu.c`、`arch/x86/quants.c`、`vec.h`、CUDAの `mm.cu`、`mmvq.cu`、`mmq-few.cu`、`quantize.cu`、`vecdotq.cuh`、`fusion.cu`、`ggml-cuda.cu`、`internal-ops.cu` はmainとバイト一致。fork-bound-srcの `nemochonk.cpp`、`llama-graph.cpp`、`llama-moe-cache.cpp` もmainと一致しました。
- [runner.py:46–60](evidence/runner.py.txt) は `TRIAL_LIB` を `LD_LIBRARY_PATH` の先頭へ追加します。診断では `count-sample.so` と `fixed-logits.so` をプリロードします。実ライブラリのハッシュは[既報の試作版](../MOE-DECODE-SCREEN.md)と一致し、`libllama.so.1` に `nano_depth_read_counters` の公開シンボルがあります。既存ログの `NANO_LAYER` はtrial2固有です。プロセスの全マッピング、全カーネルの実行名、再ビルドによるバイナリ同一性までは確認していません。

以下の行番号はtrial2の複製か、指定したmainのコミットに対するものです。mainのパスは `src-cache/` 以下、CPU/CUDAの短縮パスは `ggml/src/ggml-cpu/` と `ggml/src/ggml-cuda/` 以下です。

## 1. dynamic分担制御

### 現行設計

mainの `cache_assign` は固定比率の端数を層ごとに保存します。trial2はこの計算を残し、条件を満たす場合だけCPU件数を上書きします。重みキャッシュはグループで共有し、学習表は物理層ごとです。今回のMCT1は全40層中28 MoE層、512 Expert/層、選択10件、1グループです。

**固定式。** `trial2/internal-ops.cu:293–345 cache_assign` では選択IDを重複排除してミス数を m とし、満杯時だけ q = round(65536 × CPU分担率) を使用します。端数 r は層ごとに保持します。

```cpp
const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
carry[il] = (int32_t) (acc & 0xffff);
n_keep    = (int) min(acc >> 16, (uint64_t) n);
```

固定値は min(m, floor((m×q+r)/65536))。0.5なら奇数ミスで切り上げと切り下げを交互に使います。dynamicでも端数は先に進みますが、実際に選んだCPU件数との差を戻す処理はありません。0.5は平均分担を拘束する値ではありません。

**有効条件。** `trial2/llama-moe-cache.cpp:1114–1115,1868–1875,2298–2303,3131–3175` のグラフ内経路は1〜8トークン、デバイス状態有効、評価コールバックなし、必要スロット数とCPU余力などを確認します。CPU分担ではスレッド数＋2が論理CPU数以下。さらに `internal-ops.cu:238–247,337–343,501–524` で1トークン、最大10ルート、拡張carry、満杯、0 < q < 65536 のときだけ学習します。`NANO_BALANCE_FIXED` は値に関係なく存在すれば選択を固定し、計測は継続します。

**候補と学習。** [nano-balance.h:19–58](trial2/nano-balance.h.txt) の `nano_choose` と `nano_record` が全ロジックです。層とミス数 m ごとに、CPU件数 c の候補を L = max(0, floor(m/2)−1) から H = min(m, ceil(m/2)+1) までに制限します。幅 w = H−L+1。例えば m=5 は1〜4、m=10 は4〜6。候補幅は実測に応じて広がりません。

```cpp
if (visits < 4 * width || visits % 32 == 0) {
    const uint32_t shift = visits < 4 * width ? visits : visits / 32;
    return low + shift % width;
}
...
if (t && t <= best + best / 50) return c;
...
const uint32_t clipped = t && ns > 2 * t ? 2 * t : ns;
t = t ? (7 * t + clipped) / 8 : ns;
```

初期4w回は候補を4周し、その後は同じ層・同じmの有効観測が32回増えるごとに1回、候補を順番に試します。通常は観測済みの最短値から2%以内で最大のcを選びます。未観測だけなら固定値へ戻ります。初回は実測値、以後は上側だけ前値の2倍に制限した指数移動平均。整数nsで切り捨て、更新率1/8です。0または100 ms超は無効。32 bitのタイマー差は符号なしで扱います。サンプル数は記録するだけで信頼区間や外れ値の下側は考慮しません。

**評価対象。** `internal-ops.cu:228–242,339–343,926–938,1060–1072`。開始は件数選択直後、終了は `host_add` の先頭ブロックの先頭スレッドです。CRFの更新とミス数の算出は開始前、CPU結果の実加算と最終Router重み付き和は終了後。分岐完了時刻は `NANO_BALANCE_TIMING` 時だけ挿入する診断マーカーです。通常の速度測定にも合流時刻の学習はあります。目的関数は合流入口までの時間で、CPU/GPU個別時間、PCIeバイト数、将来のキャッシュヒット率を直接最小化しません。

**キャッシュとの関係。** `internal-ops.cu:171–225,307–312,345–445,449–464`。ミスはCRFを更新後、昇順、同値ならID昇順でCPUへ割り当てます。仮のゼロスロットが不足すると補充側に戻します。GPU補充は残りをID順に処理し、満杯時は各クラスの候補から age/2^class が最大のものを追い出します。選択中の同一層のExpertは保護します。ヒットは後続のbookで更新します。CPU分担増加は当該ステップの転送を減らしますが、将来GPUに残るExpertも変えます。

### 実測と原因

[各層の実測値](evidence/layers.csv) · [動的−固定の層別差](evidence/layer-deltas.csv)

`count-sample.cpp:12–21` と `diagnose.py:47–65` はサンプラーの32回目と480回目の差を採取します。1回目はprefill末尾のlogitsなので、各層のdecodeカウンターは31→479。28層×448ステップ×10件を照合しました。時刻は層別の積算µsを448で割ったms/tokenです。GPU待機は層ごとの正の差の和で、CPUとGPUの列を加算すると二重計上になります。

| 実行 | GPUヒット | GPU補充 | CPU件数 | 合流 | CPU側終了 | GPU側終了 | GPUのCPU待ち |
|---|---:|---:|---:|---:|---:|---:|---:|
| zen2-fixed1 | 89,122 | 18,159 | 18,159 | 10.505 | 9.711 | 8.625 | 1.774 |
| zen2-fixed2 | 89,122 | 18,159 | 18,159 | 10.602 | 9.813 | 8.666 | 1.831 |
| diag-dynamic | 89,329 | 19,450 | 16,661 | 10.619 | 9.273 | 8.912 | 1.603 |
| zen2-repeat | 89,284 | 19,721 | 16,435 | 10.952 | 9.551 | 9.026 | 1.823 |

dynamic再測定ではCPUが1,724件減り、ヒットは162件増えたので、差し引き1,562件をGPUへ追加補充しました。1件3,342,336 bytesで、129.20→140.31 MiB/token。ミス中のCPU比率は50.0%→45.46%。2回平均ではGPU側終了が0.323 ms遅く、CPU側は0.350 ms早く、合流が0.232 ms遅くなりました。CPU待ちの短縮は平均0.089 msです。26/28層でCPU件数が減り、27層で補充が増え、23層で合流が遅くなりました。

層32はCPU担当が平均444→333.5件で合流が12.59 µs/token短縮。層17では555→612件で28.49 µs/token悪化。層4ではCPU件数がほぼ同じでも26.42 µs/token悪化しました。**直接確認できる原因は補充先への配分の偏りとGPU側の時間増加です。** 学習時の各候補の時刻、実際の探索順、転送の競合、Routerの変化は個別に残っていません。どの要因が選択を変えたかは未確定です。

### 追従性と改善案

CPU高速化で合流が短くなる候補は、探索で再観測できれば選ばれます。ただしm=10でCPUを7件に増やす選択はできません。低頻度のmでは再探索が遅く、1候補の再訪におおむね32w回の同一条件が必要です。更新後の約半減にはその候補の観測が約5回必要です。局所最適化は可能ですが、全体の転送量やキャッシュ方針への収束保証はありません。

提案は固定50%を対照に、実測時間のばらつきより小さい差では現在の割当を維持し、同等なら補充を減らす方式です。CPU高速化後に固定比率の掃引で候補範囲外の利得を確認した場合だけ探索幅を広げます。比較には各層のm、c、候補値、探索フラグ、前後のCRFと補充バイト数、合流時刻を保存します。入力の位相が変わった時の学習表の再初期化と、固定分担への復帰条件も評価します。現在は `llama-moe-cache.cpp:2187–2192` がcarryの先頭だけをコピーしており、学習表の明示的なリクエストごとのリセットはこの箇所にはありません。

## 2. CPU・GPUの数値差とTeacher Forcing

### 実際の経路と数値上の違い

NemoChonkのMoEには別のgate行列がありません。`src/models/nemochonk.cpp:169–182,322–350` の `build_moe_routed` はRouterと潜在入力を独立に計算します。Upは768→4096、Downは4096→768です。Routerの重み付けはExpert出力合流後。推論時のK/VのQ8_0は、Expertの入力を一時量子化する形式とは別です。

```cpp
auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
auto * latent = build_lora_mm(l.ffn_latent_down, routed);
latent = build_moe_ffn(latent,
        l.ffn_gate_inp,
        l.ffn_up_exps,
        nullptr,
        l.ffn_down_exps,
        l.ffn_exp_probs_b,
        hparams.n_expert, hparams.n_expert_used(il),
        LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
        hparams.expert_weights_scale,
        (llama_expert_gating_func_type) hparams.expert_gating_func,
        il, logits);
```

`src/llama-graph.cpp:2001–2024,2623–2645,2665–2678,2757–2799` の `build_moe_ffn` と `build_lora_mm_id` は、GPUではキャッシュ重みとスロットID、CPUでは元重みとExpert IDを `ggml_mul_mat_id_ext` に渡します。下記は1トークンの標準経路です。各呼び出しを記録したGPUトレースはありません。

| 段階 | CPU | GPU |
|---|---|---|
| 行列演算への入口 | trial2の `serve:1993–2024` → CPUバックエンド → `ggml-cpu.c:2068–2070` → `ggml_compute_forward_mul_mat_id:1733–1929` | `mm.cu:560–595,857` の `ggml_cuda_mul_mat_id` → `ggml_cuda_mul_mat_vec_q`。1トークンのMXFP4はこの条件でMMVQへ進む。 `mmq-few.cu:1688–1690,1709–1727` はID付きでMMVQの上限を超えた場合にfew-rowを選ぶ |
| 入力量子化 | `ggml-cpu.c:276,290–294,1750–1751,1792–1828`。MXFP4の相手はQ8_0。32要素ごとに最大絶対値a、FP16のd=a/127、FP32の逆数係数127/aを使用 | `mmvq.cu:1726–1736` で既存のQ8_1があれば再利用、なければ `quantize.cu:163–210` の `quantize_q8_1`。FP16のdとd×整数和をhalf2で保持 |
| 丸め | `arch/x86/quants.c:302–352`。FP32の積を最近接、同距離で偶数へ丸める | `roundf(xi / d)` は同距離でゼロから遠い方。逆数の乗算と除算は境界近くでも差が出る。CUDAビルドには `-use_fast_math` |
| 重み | `ggml-common.h:237–242,1162–1165` の32値・17 bytes、倍化されたE2M1表。E8M0の半分を使用 | 同じ表と重み。E8M0の値に0.5を掛ける。Q8_1の追加和はこの内積で参照しない |
| 内積 | `arch/x86/quants.c:69–72,1000–1045` の `ggml_vec_dot_mxfp4_q8_0`。符号調整、整数ペア積和、4値ごとの整数和、8レーンのFP32 FMA。偶数・奇数ブロック別に累積し水平和 | `mmvq.cu:56,87,919–1040,1527–1528` → `vecdotq.cuh:314–335`。DP4Aで整数累積し、部分和をFP32へ変換、スケール適用後にレーン・ワープ間で集約。CPUと同じ順序にはならない |

直接の根拠は次の式です。両方ともゼロのブロックでは量子値を0にします。

```cpp
// CPU arch/x86/quants.c:331–348,1040–1044
const float id = ( maxScalar != 0.0f ) ? 127.f / maxScalar : 0.0f;
v0 = _mm256_mul_ps( v0, mul );
v0 = _mm256_round_ps( v0, _MM_ROUND_NEAREST );
accum1 = _mm256_fmadd_ps(scale0, _mm256_cvtepi32_ps(p_1), accum1);
sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));

// CUDA quantize.cu:197–209 と vecdotq.cuh:328–335
const float  d = amax / 127.0f;
const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
y[ib].ds = make_half2(d, d * sum);
const float d = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(bq8_1->ds);
return d * sumi;
```

**同じ入力・同じExpertでも結果は変わり得ます。** 例えば1ブロックの最大絶対値が127で別の要素が+0.5なら、d=1でCPUの量子値は0、CUDAは1です。この差は加算順の違いより前に生じます。実データでの発生回数は未取得です。スケール式は通常の有限値で対応しますが、`ggml-impl.h:532–548` と `common-float.cuh:5–18` は特殊な指数の扱いが異なり得ます。実際の指数分布、FTZ、GPUのFMA命令の有無は未確認です。CUDA側の `tmp += d*sumi` はコンパイラが縮約でき、ソースだけから命令単位の断定はできません。

**活性化は16で滑らかに制限したReLU二乗です。** `nemochonk.cpp:27` が `relu_clamp = 16.0f` を設定。 `llama-graph.cpp:2213–2218,2757–2766` は次のグラフを作ります。

```cpp
x = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f/limit)), limit);
return ggml_relu(ctx, x);
// build_moe_ffn
cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);
cur = ggml_sqr(ctx0, cur);
```

式は max(0, 16 tanh(x/16))²。CPUは `vec.h:942,955` の `tanhf` とReLU、CUDAは `fusion.cu:2567–2569,2588–2590` の融合が可能です。`softcap.cu:5–15` の `tanhf(scale * x[i]) * softcap` と `unary.cu:73–76` の `r*r` が対応します。tanhの近似差がDown入力の最大値や量子化境界を変えます。最後に `llama-graph.cpp:2823–2859` でRouter重みを掛け選択順に合算。CUDAの `fusion.cu:2059–2065` と `moe-weighted-reduction.cu:19–28` は同じ順の融合和を使えるため、独立した乗算と加算との丸め差も確認対象です。

### 保存済みロジットの再照合

[fixed-logits.cpp](evidence/fixed-logits.cpp.txt) はサンプラーの戻り値を指定IDに差し替え、先に全語彙のFP32値を保存します。[diagnose.py:21–44](evidence/diagnose.py.txt) は入力IDのハッシュ、全出力ID、再利用0、切り捨てなしを検査します。[tf-metrics.py:10–39](evidence/tf-metrics.py.txt) に従い、同一manifestの各行をバイト比較しました。位置は0始まりです。

| 比較 | 入力 | 一致しない行 | 最初の差 | Top-1差の位置 | 平均KL / P99 KL | 平均NLL差 |
|---|---:|---:|---:|---|---|---:|
| dynamic同士 | 8192 | 56/64 | 64 | なし | 0.000163 / 0.002386 | +0.00234 |
| dynamic同士 | 256 | 128/128 | 0 | 50、55、117 | 0.005852 / 0.072910 | +0.02141 |
| 固定同士 | 8192 | 0/64 | なし | なし | 0 / 0 | 0 |
| 固定同士 | 256 | 0/128 | なし | なし | 0 / 0 | 0 |
| 固定1とdynamic再測定 | 8192 | 63/64 | 8 | なし | 未集計 | 未集計 |
| 固定1とdynamic再測定 | 256 | 128/128 | 0 | 117 | 未集計 | 未集計 |

dynamicの8Kでは位置0〜56の8観測点が一致。位置64の最大絶対差は0.251、観測最大は位置144の7.271。256では位置0で最大差0.962です。8Kのサンプラー32回目の総件数はdynamic同士で一致し、480回目には異なります。これは早い段階の分担の一致と、その後の差を示唆しますが、件数が等しくてもExpert IDの一致は証明できません。

**短い入力の位置0に注目します。** 同じプロセスで8Kの後に256を処理しています。新しい入力はKV再利用0でも、重みキャッシュと学習状態を引き継ぎ得ます。256の最初のlogitsは当該リクエストの1トークンdecodeを始める前です。従って、そのリクエスト中のdynamicの新しい選択だけで位置0の差は説明できません。前リクエスト終了時のキャッシュ差、16トークンのprefill経路、RouterとGPU演算の再現性を優先して調べます。固定2回が一致したことは、無条件のGPU非決定性だけを原因とする説明を弱めます。

### 切り分け手順

1. **演算単体。** 同じ層・Expert ID・同一のFP32 latentと元重みを用い、UpのQ8整数列、FP16 dのビット、FP32出力、tanh後、二乗後、Down再量子化、Down出力を段階別に比較する。同じ入力をCPU同士・GPU同士でも反復する。+0.5、−0.5、ゼロブロックと実ログの入力を分ける。
2. **量子化と加算の分離。** 同一のQ8整数列とdを両側に渡し、Q8_1の和だけを補う。整数部分和と浮動小数点の累積差を分ける。次は同一のUp出力を活性化へ与え、最後は同一の活性化済み入力をDownへ渡す。
3. **実行先とRouterの分離。** Routerのスコア、10位と11位の差、選択順、重み、latent、各IDの実行先を同じ層で採取する。順序付きID・重み・入力を固定して実行先だけを替え、次にRouterを通常へ戻す。初回差分の直前で各層の状態を比較する。
4. **状態の分離。** 冷起動の256単独と8K後の256を比較。KVだけでなくスロット、CRF、LRU、carry、学習表も固定する。16/32のubatchは別軸とし、1/8/16の経路境界も確認する。 `llama-moe-cache.cpp:2298–2303` は評価コールバックがあるとグラフ内経路を外すので、通常のcallbackによる採取は比較条件を変える。専用の診断出力で確認する。
5. **判定。** 同じ割当の基準自身の再現誤差を先に測り、全位置で平均KL≤0.001、P99≤0.01、Top-1≥99%、平均NLL悪化≤0.01を適用する。固定対固定の一致は常用構成との同等性を保証しない。ルート・割当・数値のどれが先に変わったかを記録する。

## 3. CPU側のRepacking

### 実際の選択履歴と推定精度

`trial2/internal-ops.cu:171–183` の `cache_use` は次の更新式です。減衰表の半減期128トークン、8,192以上の差では旧値を0とします。`llama-moe-cache.cpp:52–58,162–174` が表の根拠です。

```cpp
const int64_t d = st.clock[il] - st.last_use[key];
st.crf[key] = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
```

このCRFはCPU専用の頻度ではありません。GPUヒットや補充も含むExpert選択履歴です。CPUには選択直後のCRFがミス集合で低いものが渡ります。CPUで再利用される前にGPUへ昇格すると、CPU用コピーは使われません。

**再生方法。** `scripts/moe-cache-tune.py:62–95,110–126,139–285` の `read_trace`、`n_slots_of`、`ClassLRU.plan` を使用しました。MCT1から得た1グループに6,656 MiB、ゼロ枠10、常設2,077枠、固定分担0.5を設定。全履歴で状態を進め、最後の8K要求の単一トークン処理のうち層時計 [17313,17761) を集計しました。最後のdecodeは層時計17282から511ステップ。前半31ステップを除いて448ステップを採取しています。

```text
各層で選択前の非常駐IDを控える
既存の ClassLRU.plan を用い、満杯時に固定の端数方式で分担する
非常駐のまま残った選択IDをCPU担当とし、更新後のCRF・ID順に並べる
キーは (物理層, Expert ID)。同一キーの前回CPU担当からのトークン差を記録
```

**照合。** 固定の実測はヒット89,122、補充18,159、CPU18,159。再生は89,027、18,206、18,207。CPU件数差+48（+0.26%）。再生の元データは5,120 MiB・ubatch 32の別試行です。Router ID、prefill分割、GPU上でのCRF更新の丸めと順序が異なり得ます。Pythonは積と加算を別々に丸め、CUDAはFMAを使います。どの要因が差を生んだかは未確定。MCT1は実行先を記録せず、trial2の動的な時間表もありません。以下は固定分担の推定です。

[各層の実測CPU件数と再生したCRF・間隔](evidence/cpu-reuse.csv)

| 指標 | 再生値 |
|---|---:|
| CPUアクセス / 異なるキー | 18,207 / 7,287 |
| 1回だけ処理したキー | 2,513（34.5%） |
| 2回、3回処理したキー | 1,817、1,274 |
| 選択直後のCRFのP10 / 中央値 / P90 | 1.14 / 2.57 / 4.82 |
| 2回目以降のCPUアクセス間隔のP10 / 中央値 / P90 | 4 / 57 / 209トークン |
| 区間内で初回を除くアクセス | 10,920（60.0%） |

CPU担当の実測は層4で1,073件、層29で372件。再生では層4のCRF中央値2.67、間隔57、層29は2.50、73。層ごとに分布が異なります。実測のdynamicは層4で1,092/1,042件、層29で296/297件です。層全体の件数から個々の再利用は復元できません。

### 容量の評価

初期空の全層共有LRU、CPUアクセスだけで昇格、毎回のミスで変換し最古を退避する想定です。GPUへ昇格したキーもCPU側に残すため、この推定は重みの重複を許す条件です。UpとDownを一組で保持し、元のMXFP4と同じ17 bytes/32値。1組3.1875 MiBで、管理情報・アラインメントを除きます。

| CPU枠 | 追加RAM MiB | 再生ヒット数 | ヒット率 |
|---:|---:|---:|---:|
| 8 / 16 | 25.5 / 51 | 0 / 0 | 0% |
| 32 | 102 | 122 | 0.67% |
| 64 | 204 | 594 | 3.26% |
| 128 | 408 | 966 | 5.31% |
| 256 | 816 | 1,389 | 7.63% |
| 512 | 1,632 | 2,150 | 11.81% |
| 1,024 | 3,264 | 3,439 | 18.89% |
| 2,048 | 6,528 | 5,931 | 32.58% |
| 4,096 | 13,056 | 9,027 | 49.58% |

初期空の区間では無制限でも60.0%が上限です。長期運転の上限とは異なります。全28層×512個を複製すると44.625 GiB増え、RAM制約に合いません。既存の50万入力の最大RSSは48.49 GiBで、システムの他の利用分も必要です。

### 単体ベンチと本番との差

前回、配布版 `deployment/scripts/bench-zen2.cpp:77–78,90–91` で文字列中の改行を誤って保存していました。**そのままではコンパイルできません。** 今回は既存ソースを変更せず、実際に試験した [rep.cpp](evidence/rep.cpp.txt) と [配布版との差分](evidence/bench-source.diff) を収録しました。保存された20組の時間 から中央値を再計算しました。

| 入力幅 | 元形式・8枚反復 | 変換済み・8枚反復 | 毎回変換＋演算 | 元形式・64枚走査 |
|---|---:|---:|---:|---:|
| 768 | 38.717 µs | 26.880 µs | 107.971 µs | 56.476 µs |
| 4096 | 34.975 µs | 26.113 µs | 94.162 µs | 55.740 µs |

`rep.cpp:18–63,76–87` は各形状を別に測り、合成重み64枚と同一Q8_0入力を使います。8行単位の静的分割とOpenMPの並列領域で変換と演算を別々に実行します。変換は `ggml-cpu/repack.cpp:4177–4229,4305–4306`、演算は `arch/x86/repack.cpp:1700–1710` の `ggml_gemv_mxfp4_8x8_q8_0` です。

```cpp
if (mode == 2) convert(i);
run(mode < 2 ? i % 8 : i, mode == 1 || mode == 2);
```

本番はGPUと同じ元重みを保持し、1回で複数Expert、Up・活性化・Downを処理します。CPUグラフの同期待ち、PCIeとRAMの競合、Router順、入力の量子化、異なる層の参照、GPUとの合流は単体ベンチに含まれません。8枚の反復は12.75 MiBの片側行列で、1つのL3に収まる可能性があります。実際の8 Expert両行列は25.5 MiBで2つのL3にまたがります。変換後の最大絶対誤差は0.0000610と0.0001984で、ビット一致はしていません。

**推定損益。** 2行列合計のヒット時は52.99 µs、ミス時は202.13 µs。元形式を反復73.69 µsとすると損益分岐は86.1%。ヒット時の元形式を反復、ミス時を走査112.22 µsとする線形近似でも約81.3%。64枠での3.26%は大きく不足します。ミス時の追加変換は再訪時にも発生します。これらは単体時間の比較で、実推論の速度予測ではありません。

### 改善案と検証

全件変換と単純LRUは優先度を下げます。元形式でミスを処理し、CPU担当の再訪が複数回確定したキーに限って変換する入場制御なら、無駄な変換を抑えられます。GPU昇格時の削除と保持を比較し、値の再利用がなければ変換しない方式を対照にします。新形式のGPU転送にはCUDA側のデコード対応が必要です。既存の共有形式を維持し、CPU側だけ追加コピーする場合でも変換によるRAM帯域の消費が補充に干渉します。検証では実際のCPU ID列、変換・再変換回数、追加RSS、GPU補充実時間、PCIe受信量、合流時間、数値差を同一条件で比較します。

## 4. 未実施のCPU最適化とShortcut MoE

### 現行のCPUグラフ

`trial2/llama-moe-cache.cpp:3253–3286 build_experts` は `build_host_call` をGPU Expertより先に展開します。CPU側は `get_host_part:1880–1965` が同じExpert計算の部分グラフを構築します。毎回のグラフ作り直しは避け、層とトークン数で保持しています。

```cpp
ggml_tensor * t_res = build(t_input, t_sel, t_ids, false, user_data);
...
if (count == 0) {
    return;
}
...
if (ggml_backend_graph_compute(hp.backend.get(), p.graph) != GGML_STATUS_SUCCESS) {
```

`serve:1993–2024` がCPU件数0なら計算を省略します。1件以上なら対象外を−1とした10行分のIDを渡します。ホスト側には専用CPUバックエンドとスレッドプールがあります。8スレッド設定で、2個の論理CPUを空ける条件を満たします。実際のスレッド固定とL3ごとの割当は未取得です。

| 1トークンのデータ | 論理サイズ | 根拠 |
|---|---:|---|
| CPU用ID、全選択ID | 各40 B、64 B境界に整列 | `llama-moe-cache.cpp:1766–1779,1823–1826` |
| latent入力 | 768 FP32 = 3,072 B | 全CPU Expertで共有 |
| Up入力のQ8_0 | 24×34 = 816 B | 32値単位。1本 |
| Upと活性化の各出力 | 4096×10 FP32 = 160 KiB/段 | Up、scale、tanh、scale、ReLU、sqrの6段 |
| Down入力のQ8_0 | 128×34×10 = 43,520 B | 全選択行分 |
| Downの結果 | 768×10 FP32 = 30 KiB | host_addがCPU担当行のみ参照 |

この表は論理サイズです。実際の割当とピークRSSを示すものではありません。専用部分グラフは `get_host_part:1933–1965` で非ビューの未割当テンソルを積算し、トークン数別にscratchを共有します。上の中間6段は合計960 KiB。さらにID管理と量子化用の作業領域を使います。ホスト通信領域は最大トークン数に合わせて確保されます。

**同期と無駄。** `ggml-cpu.c:1792–1861` の `ggml_compute_forward_mul_mat_id` は、全入力行のQ8化と先頭スレッドのID整理を並行し、同期後に担当Expertを計算します。

```cpp
if (i02 == -1) {
    memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*nb0);
    continue;
}
...
ggml_barrier(params->threadpool);
```

1トークン時は `ggml-cpu.c:1870–1929` で64行を単位にし、Upは64チャンク、Downは12チャンク。担当外の行列積を省く一方、ゼロ化した行も活性化とDownの入力量子化に渡ります。`ggml_get_n_tasks:2471–2519,2562–2581` でscale、tanh、ReLU、sqrは各1タスク、行列演算は全スレッドです。`ggml_cpu_try_fuse_ops:3270–3302` の融合はRMS_NORMとMULのみ。`ggml_graph_compute_thread:3343–3370` は通常ノード間とグラフ末尾で同期します。単純な7ノードなら6回のノード間同期、2回の行列内同期と末尾同期があります。実際の時間は未計測です。

平均CPU担当は固定で1.45件/層、dynamic再測定で1.31件/層。分担がある層では一部の行が不要ですが、0件の層はグラフを呼びません。ログには非ゼロの層数がないため、全体の無駄な行数をこの平均から断定できません。

**提案。** まず1トークン・MXFP4・通常のNemoChonk経路だけを対象に、CPU IDを一度選別し、Up入力を一度Q8化。担当行だけUpを計算して32要素ごとに現行と同じscale、tanhf、scale、ReLU、二乗、Q8_0量子化を施します。Downは元の行順に散布し、GPUが読む行とレイアウトを維持します。量子化済みDown入力は全行が必要なので、UpからDownの境界には同期を残します。CPU側の結果を加える位置は変更しません。

最初は元のAVX2内積と丸めを維持し、並列化とバッファ削減だけを比較します。32要素の境界とスレッドの分割を揃え、タイル境界で最大値が変わらないことを確認します。複数トークン、LoRA、特殊スケール、別の活性化は汎用経路を維持します。検証はCPU結果の全行ビット比較、担当外行の扱い、0・1・複数担当、全層の同期数とCPU終了時刻、GPU待機の順です。

### Shortcut MoEの依存関係

`src/models/nemochonk.cpp:238–283 build_trunk` では、Attention用の読出しと選択Expert用の読出しは同じ更新前のstreamsを使います。

```cpp
auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
auto * pending = shortcut && expert_parallel && expert_parallel->enabled(il, n_tokens) ?
    build_moe_routed(shortcut, il) : nullptr;
```

`expert_parallel` は別の分散経路です。試験設定にその有効化はなく、`llama-graph.cpp:2623–2632` は有効時にキャッシュ経路より先にreturnします。従って、trial2のローカル分担に既存のpendingをそのまま流用していません。通常は `build_mqa` または `build_gdp`、Attention側のwrite、FFN読出しの後に `build_moe` が `build_moe_routed` を構築します。

**依存する部分。** Shared Expertは更新後のstreamsを読むため、Attentionの完了が必要です。Routerとlatent_downは更新前のshortcutだけで決まります。選択Expertの結果はRouter重み付け、routed RMSNorm、latent_upを経てShared Expertと結合します。次層は最後のwriteが終わるまで開始できません。前段のKVや再帰状態を更新する処理の順序も維持します。

**既存の並列化と合流点。** `trial2/llama-moe-cache.cpp:3175–3216,3253–3286`、`trial2/internal-ops.cu:643–685,740–786,789–835,890–920,926–950,1027–1094`、`ggml-cuda.cu:2816,2863` が根拠です。GPUは補充用のサイドストリームで元重みを読み、ヒット側を主ストリームで計算します。補充側の計算は必要な転送の完了を待ちます。CPUへはIDとlatentをホスト領域へ渡し、`host_call_gate` と `host_call_serve` が呼び出しを処理します。主ストリームはCPU結果の読取り前に待機し、`host_add` がCPU担当行だけを加算します。ホスト側の呼び出しが投入スレッドを一時的に占める可能性があります。

#### 現行の順序

以下はコード上の順序です。並列区間の長さは実測していません。

```mermaid
sequenceDiagram
    participant G as GPU 主ストリーム
    participant F as GPU 重み補充
    participant C as CPU Expert
    G->>G: 更新前のstreamsからAttention入力とshortcutを参照
    G->>G: MQAまたはGDP → Attention側write → FFN読出し
    G->>G: shortcutからRouter・latent_down・割当
    G->>F: GPU補充を発行
    G->>C: host_callでIDとlatentを渡す
    par CPU担当
        C->>C: Up → 活性化 → Q8化 → Down
    and GPU補充とヒット計算
        F->>F: Up・Down重みをGPUへ転送
        G->>G: ヒットExpertを計算
    end
    F-->>G: 必要な重みの転送完了
    G->>G: 補充Expertを計算しヒット側と合算
    C-->>G: CPU結果の利用可能通知
    G->>G: host_add → Router重み付き和 → routed RMSNorm
    G->>G: Shared Expert・latent_up → 結合 → FFN側write
```

#### 改善案の順序

```mermaid
sequenceDiagram
    participant G as GPU 主ストリーム
    participant F as GPU 重み補充
    participant C as CPU Expert
    G->>G: 更新前のstreamsからAttention入力とshortcutを参照
    G->>G: shortcutからRouter・latent_down・割当を先に計算
    G->>F: 補充開始
    G->>C: IDとlatentを先に渡す
    par CPU担当
        C->>C: Up → 活性化・Q8化 → Down
    and GPU補充
        F->>F: Up・Down重みをGPUへ転送
    and GPU主処理
        G->>G: MQAまたはGDP → Attention側write → FFN読出し
        G->>G: Shared ExpertとGPUヒットExpertを順に計算
    end
    F-->>G: 補充Expertの計算前に必要な重みを確認
    G->>G: 補充Expertを計算しヒット側と合算
    C-->>G: host_addの直前で結果を確認
    G->>G: host_add → Router重み付き和 → routed RMSNorm → latent_up
    G->>G: Shared結果と結合 → FFN側write
```

図の並列区間は依存上の許容範囲です。GPU主処理の終了直後にCPUの完了を待つ必要はありません。同じ主ストリーム内のGPU演算は直列です。実装時は `host_call` の発行と `host_add` の展開を分け、`ggml_build_forward_expand` で早く展開した結果が合流を前倒ししないようにします。 `host_reads_call`、fillのメモリ重複検査、呼び出し引数を保持するグラフ依存を確認します。GPUのアロケータによるバッファ再利用で意図しない待ちが起こる可能性があります。

**実装上の制約。** `hp.base`、`hp.off_result`、`hp.scratch` は共有です。同一層内の前倒しであれば最初は1件の未完了呼び出しに限定できます。複数層を同時に発行すると専用スロットと寿命管理が必要です。GPU補充は独立の転送装置だけを使うわけではなく、`cache_fill` カーネルがGPUの実行資源と帯域を消費します。Attentionと補充が競合すれば、CPU待ちが減っても総時間は悪化します。

**検証。** 同一の分担、スロット、Router IDで現行、CPUだけ早期発行、CPUと補充の早期発行、Sharedの先行実行を順に比較します。MQAとGDPを分け、発行からCPU開始、転送開始・終了、GPU主処理、host_addの入口、次層の開始を記録します。各区間の重なりと層全体の完了時刻を照合します。dynamicのタイマーは早期発行後にAttentionも含むため、既存の学習表と比較する前に観測区間を再定義します。

### CPU Expertの処理順の比較

```mermaid
sequenceDiagram
    participant H as CPUグラフ
    participant W as 8ワーカー
    participant B as 作業領域
    H->>W: Up用にID整理と入力Q8化
    W->>W: 同期して担当行を計算
    W->>B: Upの10行を格納
    loop scale・tanh・scale・ReLU・sqr
        H->>W: 1タスクで全行を処理
        W->>B: 中間結果を格納
        W->>W: ノード間同期
    end
    H->>W: Down用のID整理と全行再量子化
    W->>W: 同期してDownを計算
    W->>B: 出力を格納し末尾同期
```

```mermaid
sequenceDiagram
    participant H as CPU専用経路
    participant W as 8ワーカー
    participant B as 作業領域
    H->>W: 有効IDを一度整理し入力をQ8化
    W->>W: 同期して担当行のUpを計算
    loop 担当Expertの32要素単位
        W->>W: 同じ活性化と丸めを適用
        W->>B: 担当行のQ8_0だけ格納
    end
    W->>W: 同期してDownを計算
    W->>B: 元の選択順へ散布し末尾同期
```

## 5. 次の改善方針

### 性能予算と優先順位

50万入力の既存ログではGPU平均88.8%、CPU平均7.74コア相当、VRAM最大15,734 MiB、PCIe受信8,233 MB/s。25万では7,278 MB/s。GPUカウンタはディスプレイや他の転送を含みます。50万でのカーネルごとの時間、CPU待ち、Expert割当は未取得です。別の10万入力プロファイルでは153ステップの35.92 ms/token中、Q8行列ベクトル積11.91 ms、MoE補充6.76 ms、Attention採点0.78 ms、上位行選択0.33 ms、マスク・インデックス生成0.18 ms。重なる時間は2.29 msでした。異なる構成の値を50万の所要時間に加算することはできません。既存プロファイルはLinuxのlogs/depth40-p0rnwsv5に保存 · [50万入力の実測](../DECODE-40.md)

| 順位 | 候補 | 期待効果と判断の根拠 | 難易度 | 品質リスク | 追加メモリの目安 |
|---|---|---|---|---|---|
| 0 | 長文で遅くなる区間の特定 | 250K→500Kの5.86 ms差を説明する。単独の高速化効果はなし | 中 | 低。診断マーカーの影響を分離 | ログ用バッファ。推論常駐増は不要 |
| 1 | Shortcut MoEでCPU・補充を先行 | 8Kのdynamicで観測したCPU待ち1.60〜1.82 msが待ち除去の参考上限。GPU転送の隠蔽は別に測る | 高 | 中。バッファ寿命、KV・再帰状態、合流順 | 同時1件なら既存ホスト領域を再利用可能。GPU生存期間延長分は未測定 |
| 2 | CPUの有効行限定、活性化と再量子化の融合 | 1タスクの5段と余分な行を削減。短縮量は未測定。候補1と重なる | 中 | 低〜中。同一丸め、32要素境界を維持 | 追加小。中間6段の論理960 KiBを削減できる余地 |
| 3 | 長文で増加したGPU処理の最適化 | 増加区間が判明した処理に限定。Q8 GEMV、KV・Index処理、補充と主ストリームの競合を分離 | 高 | 中〜高。集約順、索引、精度 | 現在のVRAM余裕は約642 MiB。増設を前提にしない |
| 4 | 固定基準で分担を再調整し、必要時のみdynamicを改良 | 現在の動的制御は平均合流+0.232 ms。固定に戻すこと自体の期待差は同条件のこの値まで | 中 | 中〜高。実行先の変化でロジットが変わる | 現行の分担状態は40層×1,068 B、約41.7 KiB。追加は統計量依存 |
| 5 | CPUの少数キーだけ再配置 | 単純LRUの再生は64枠で3.26%。変換コスト回収の見込みが低い | 中 | 中。内積の加算順が変化 | 64枠204 MiB、128枠408 MiB |
| 6 | 4行AVX2、静的分割、全行プリフェッチの再試行 | 前回の単体比較で再現性ある改善なし。異なるボトルネックが見つかるまで保留 | 低〜中 | 低〜中 | 小 |

**判定順。** 固定分担のビット一致を出発点に、単体→固定列→自然生成で確認します。早期発行がCPU処理を隠せた場合、融合の利益は単独のCPU時間短縮より小さくなります。逆に、CPU側の余力が増えても、PCIe削減やGPU完了の改善につながらなければ速度は上がりません。各候補の節約量を足し合わせず、同じ実行での総時間を比較します。

次回の診断では、同じ入力系列の250Kと500KでGPUの時間軸、CPUホスト呼び出し、PCIe補充、DRAM帯域、L3ミス、実スレッド配置、スワップを同時に確認します。現環境では `perf_event_paranoid=4` でIPC・L3・DRAMの取得に制約があります。実測済みの単体速度を実RAM帯域として扱わないことが重要です。

最終評価は実入力500,000、再利用0、切り捨てなし、16,384・32,768生成を各3回、各中央値40 tok/s以上です。現在は両方とも正式測定0回。数値・品質・安定性と速度を同じ構成で判定します。

## 付録　調査資料の読み方

[mainの該当行と関数の抜粋](evidence/main-excerpts.txt) は指定コミットの行番号を付けた参照用資料です。

- [trial2-vs-main.patch](trial2-vs-main.patch) に試験固有の差分を集約。追加の `nano-balance.h` と診断用コードを含みます。元のファイルは [trial2/](trial2/) のテキスト複製です。
- Linuxの各server.logの実測カウンター は4試行の各2点。 [層別集計](evidence/layers.csv) は各層の差分、[層別比較](evidence/layer-deltas.csv) はdynamic 2回平均−固定2回平均です。時間の列は1トークン当たりのµs、件数は448ステップの合計です。
- [CPU再利用](evidence/cpu-reuse.csv) は再生値と実測件数の比較です。元データは `nano-rpc/logs/moe-screen-dec27/routing.mct`。再生は既存の `scripts/moe-cache-tune.py` のクラスを利用し、CPU側LRUをオフラインで集計しました。
- [診断スクリプト](evidence/diagnose.py.txt) · [サンプリングのフック](evidence/count-sample.cpp.txt) · [固定出力のフック](evidence/fixed-logits.cpp.txt) · [品質指標](evidence/tf-metrics.py.txt) は使用時の複製です。推論用バイナリ、モデル、生成したロジットは同梱していません。
