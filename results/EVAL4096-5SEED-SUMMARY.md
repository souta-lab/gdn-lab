# 4,800-step eval-precision extension — five-seed summary (eval_n=4096)

Follow-up executed under `PREREG-4800-EVAL-EXTENSION.md` §5: the seed-0
pilot (commit `c37f522`, PR #34) returned the pre-registered verdict
**Consistent**, so seeds 1, 2, 3, 4 were each run exactly once under the
identical protocol (no re-runs, no re-rolls) and the five-seed
`p=24` / `p=32` means were recomputed at `eval_n=4096`.

Sources: raw files `results/length_sweep_attn2L_t16_4800_nope_curric4816_seed{N}_eval4096.{csv,json}`
for N = 0..4 (seed 0 from `c37f522`; seeds 1–4 committed alongside this
summary). Reproducibility: every seed's `final_loss` in the eval4096
sidecar is identical to the published eval512 run of the same seed
(e.g. seed 0: 1.574957), confirming the training runs are the published
ones and only the evaluation size changed.

## Per-seed values (eval_n=4096)

| seed | final loss | p=24 | p=32 |
| --- | --- | --- | --- |
| 0 | 1.5750 | 43.41% | 32.86% |
| 1 | 1.2211 | 46.39% | 35.21% |
| 2 | 1.7687 | 39.65% | 30.86% |
| 3 | 1.4968 | 39.28% | 31.76% |
| 4 | 1.1020 | 39.38% | 31.40% |

## Five-seed means with separated error components (§5)

| endpoint | 5-seed mean | across-seed SE | binomial SE of the mean | published eval512 mean (PR #30) |
| --- | --- | --- | --- | --- |
| p=24 | **41.62%** | ±1.42 pt | ±0.34 pt | 43.28% ± 0.93 SE |
| p=32 | **32.42%** | ±0.77 pt | ±0.33 pt | 33.05% ± 0.87 SE |

Variance decomposition (observed across-seed variance of the five
per-seed accuracies, in pt²):

| endpoint | observed variance | binomial component | genuine seed variance | seed share |
| --- | --- | --- | --- | --- |
| p=24 | 10.07 | 0.59 | 9.48 | 94% |
| p=32 | 2.97 | 0.53 | 2.43 | 82% |

As designed in §5, raising `eval_n` to 4096 shrinks the binomial
contribution to the mean's SE to ≈0.34 pt, so the reported uncertainty
is now dominated by genuine across-seed variance, reported separately
above as required. The eval4096 means sit 1.66 pt (p=24) and 0.63 pt
(p=32) below the eval512 five-seed means; both differences are within
the combined standard errors of the two estimates.

## All lengths (five-seed means, eval_n=4096, across-seed SE)

| length | mean | across-seed SE |
| --- | --- | --- |
| p=4 | 95.27% | ±0.65 pt |
| p=8 | 82.02% | ±1.26 pt |
| p=12 | 68.38% | ±1.59 pt |
| p=16 | 57.21% | ±1.57 pt |
| p=24 | 41.62% | ±1.42 pt |
| p=32 | 32.42% | ±0.77 pt |

Final loss across seeds: mean 1.4327, SD 0.2699 (n=5).
