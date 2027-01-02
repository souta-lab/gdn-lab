# PREREG-B2 — train16 1200 steps NoPE 収束遅延判定の seed 頑健性確認（後継B2）

登録: 2026-12-30 02:50 JST 頃（実走開始前に登録。seed は 1, 2 に固定・再ロール禁止）
原典: disp-hobby0261-0239/RESULT.md（seed0 判定）、PREREG-B-train16-1200.md、wt-0265 branch `lane/qp-hobby0265-seed-robust`（base af2d2fa）

## 問い
0261（seed0）で「NoPE 収束遅延が主因（位置は必須でない）」と判定された結果が、seed を変えても再現するか。

## 条件（固定、0261 と同一 eval 格子）
- train_pairs=16 のみ、steps=1200、batch64、AdamW lr 3e-3 constant、d_model64、heads4、1 thread/run
- eval 格子は 0261 と同一: eval_pairs {4,8,12,16,24,32}、eval_n=512、eval_seed=1000+p
- seed ∈ {1, 2}（事前固定。これ以外の seed への差し替え・再ロール禁止）
- 対象 2 条件 × 2 seed = 4 runs:
  1. conv4-abs: `length_sweep.py --runs gdn-conv4-1L --train-pairs 16 --steps 1200 --seed {1,2}`
  2. conv4-NoPE: `length_sweep.py --runs gdn-conv4-1L --no-pos-emb --train-pairs 16 --steps 1200 --seed {1,2}`
- plain-abs は対象外（0261 で対照の役割は完了。本項目の問いは conv4-abs vs conv4-NoPE の seed 頑健性）
- seed0 の対照は 0261 の既存数値（再走しない）: conv4-abs loss 0.058028 / 判定セル 99.07%、conv4-NoPE loss 0.288113 / 判定セル 95.95%、差 3.12 pt

## 判定基準（事前固定、PREREG-B と同一基準を seed ごとに適用）
判定セル = train16・eval_pairs ≤16 の 4 セルの平均 accuracy。
- seed ごとに: conv4-NoPE(1200) の final loss ≤ 1.0 かつ conv4-abs(1200) との判定セル差が 20 pt 以内
  → その seed では「NoPE 収束遅延」が主因（位置は必須でない）
- seed ごとに: conv4-NoPE(1200) の final loss ≥ 2.5 かつ判定セル差が 50 pt 以上
  → その seed では「位置必須」
- その間 → 部分的遅延とし、数値をそのまま報告する
- 総合判定: seed1・seed2 の両方が「収束遅延」なら 0261 判定は seed 頑健と結論する。1つでも「位置必須」または判定不能（未完走）なら、その旨を数値とともに報告し結論を保留する。
