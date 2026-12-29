# PREREG-B — train16 1200 steps: 位置必須か NoPE 収束遅延か（後継B）

登録: 2026-12-29 23:37 JST 頃（実走開始前に登録。seed 変更・再ロール禁止）
原典: qp-hobby0260-2255/RESULT.md、PREREG-next-conv4-mechanism.md 後継B節、gdn-lab main 1312e6a

## 問い
0260 で train16・600 steps の conv4-NoPE が収束崩壊（final loss 3.1901、eval≤16 で 11.5–20.9%）したのは、
(A) 位置情報が train16 で必須だからか、(B) NoPE の収束が遅いだけで steps を倍にすれば脱出するか。

## 条件（固定）
- train_pairs=16 のみ、steps=1200、seed=0、batch64、AdamW lr 3e-3 constant、d_model64、heads4、1 thread/run
- eval 格子は 0260 と同一: eval_pairs {4,8,12,16,24,32}、eval_n=512、eval_seed=1000+p
- 対象 3 条件:
  1. conv4-abs: `length_sweep.py --runs gdn-conv4-1L --train-pairs 16 --steps 1200`
  2. plain-abs: `length_sweep.py --runs gdn-1L --train-pairs 16 --steps 1200`
  3. conv4-NoPE: `length_sweep.py --runs gdn-conv4-1L --no-pos-emb --train-pairs 16 --steps 1200`
- 600 steps の対照は 0260 の既存数値（再走しない）: conv4-abs loss 0.2528 / conv4-NoPE loss 3.1901 / plain-abs loss ≈3.29

## 判定基準（事前固定）
判定セル = train16・eval_pairs ≤16 の 4 セルの平均 accuracy。
- conv4-NoPE(1200) の final loss ≤ 1.0 かつ conv4-abs(1200) との判定セル差が 20 pt 以内
  → 「NoPE 収束遅延」が主因（位置は必須でない）
- conv4-NoPE(1200) の final loss ≥ 2.5 かつ判定セル差が 50 pt 以上
  → 「位置必須」（1200 steps でも未収束域）
- その間 → 部分的遅延（1200 steps では脱出途上）とし、数値をそのまま報告する
plain-abs(1200) は対照: plain も 1200 で脱出するかを見る（conv 固有性の切り分け）。
