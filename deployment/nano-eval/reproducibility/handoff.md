# 別チャット用要約

nagato0614/llm-rpc の96bb49823を基点に、Nano MXFP4単面LWの既存31比較と正式stable FSM1の再現性を解析済み。報告書は deployment/nano-eval/reproducibility/README.md。Macの ~/project/llm/l2-analysis-data/positions.jsonl に全6,784行のTop10と位置別指標、Linuxの ~/project/llm/nano-mac-rpc/s0-repro-96 に集計用証跡を保存。旧 long-lw-292233-l2 を保護。再測定不要。

256入力でS0を含む3独立起動、分割上限128・64は全ロジット一致。32分割は末尾が32＋28＋4になり平均KL 0.001486、Top1 96.88%。同プロセスのKVなし反復、Warm、別入力先行も不合格。履歴を揃えると同じ差が再現し、第3層で同一Expertの担当が変わった。8K独立起動は完全一致、Warmは平均KL 0.000924、P99 0.009310、Top1 99.61%で合格。L2の8K品質は未測定。

19案の逆転は延べ64件すべてSの2位、8位置に集中し42は17案。KL総和に占める逆転行は8.26%。B・Mean9・Miss2の平均KLは履歴を変えたstableの観測範囲内だが、位置別上限超過は32・23・18行。Probe7はSの担当表依存の診断限定。全19案の不合格、現行閾値、常用配備を維持。推奨順は履歴を対にした評価、CPU/GPU共通演算の検討、担当固定は診断用途。Bの保存速度276.30 tok/sと品質を両立した版はない。20案目や新規高速化には着手せず終了。
