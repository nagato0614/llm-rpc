# Nano単面LW 引き継ぎ

2026年12月30日、実行ID long-lw-292233-l2。基点 ea25d6edf。S＝正式FS＋MTP-1、G＝旧LWのGPU配置、B＝SWEEPの単面版、C＝修正候補。常用はSのまま。品質と速度の両立は未達。

- [報告書](L2.md) と [S参照台帳](L2-REFERENCE.md) を先に確認。B対Sの直接比較は平均KL 0.002129、P99 0.015280、Top1 97.66%。以前のB対GのKLを合成しない。
- [全30比較](L2-quality.csv) のうち通常候補18案は256入力で不合格。平均KL最小はHist2の0.001793。長い条件、機能と速度は未判定。速度CSVは旧SとBだけ。
- GPUでCPU担当相当の行の量子化・積和順序・融合活性化を整合し、通常順の仮のLRUで復帰し、9層分の非ゼロのcpu_accを保存した。Probe7は入力220、252、256およびDecode後の状態と全128行のロジットがSと一致した。これは256入力限定の担当固定診断。Sの担当表、正解列、事前実行に依存する方法は採用不可。
- 未解決は、第2ubatchの初期層からまだ計算していない後段層のキャッシュ追い出しをどう扱うか。Rank8は仮の通常順に対して114/61600選択で推定が外れた。第4層・位置33・順位1のExpert 246が初出。次の検証ではこの位置の退避順とCRF・LRUの変化を追い、既存のPressure7、Rank8と比較する。同じSを再測定しない。
- Linuxの ~/project/llm/nano-mac-rpc/long-lw-292233-l2 に参照ロジット、ハッシュ、失敗記録、progress.json、progress.md、timeline.jsonl を保存。Macは ~/project/llm/long-lw-292233-l2/results。再集計は [l2.py](l2.py) の audit または report。専用サーバーは終了。MacとLinuxの既存mainには分岐・未コミット変更があり、同期や上書きはしていない。
