# Pre-registration: 4,800-step NoPE 4→8→16 — p=24 / p=32 evaluation-precision extension (seed-0 pilot)

Status: **registered before any run of this protocol.** No run under this
document has been executed yet. Registered 2026-12-31 by lane
`disp-hobby0303-1745` (queue item `q-hobby-repos-0303`), on top of
`origin/main` at `27a9be1` (merge of PR #30).

## 1. Where this comes from (all numbers with sources)

- PR #30 (merged 2026-12-31, `6878e56`) confirmed the 4,800-step budget
  effect at five seeds for the `attn-2L` NoPE 4→8→16 curriculum:
  `p=16` **55.39% ± 1.91 SE** (n=5) vs 48.59% ± 1.14 SE at 2,400 steps.
  The same table reports the extrapolation tail at the same budget:
  `p=24` **43.28% ± 0.93 SE**, `p=32` **33.05% ± 0.87 SE** (n=5,
  `eval_n=512` per length; README "Budget follow-up" table on `main`).
- Seed-0 values at 4,800 steps (same source): `p=16` 57.03%,
  `p=24` 42.97%, `p=32` 33.98%, final loss 1.5750.

## 2. Overlap audit — why the obvious next steps are NOT this experiment

Checked against branch `lane/qp-hobby0300-1607-9600` (worktree
`gdn-lab-wt-0300`, tip `3ccabd8`) and `main`:

| Candidate | Verdict | Source |
| --- | --- | --- |
| 9,600-step seed-0 pilot | **Already done — duplicate.** p=16 56.64% vs paired 4,800-step seed-0 57.03%, Δ −0.39 pt, inside its pre-registered \|Δ\| ≤ 2 pt "no signal" band; budget axis read as saturated at seed 0. | `3ccabd8` on `lane/qp-hobby0300-1607-9600`; its README "Third doubling" paragraph |
| 9,600-step multi-seed replication | **Ruled out by that branch's own pre-registered rule** ("no multi-seed replication at 9,600 steps is queued"). Re-opening it here would break a registered stopping rule. | same |
| Extending eval to p=48 / p=64 | **Infeasible without redefining the task.** `RecallConfig` requires `n_pairs <= n_keys` with `n_keys = 32`, and `length_sweep.py` caps `MAX_PAIRS = 32`. Raising `n_keys` changes the key/value vocabulary and the chance level (currently 1/32 = 3.125%), so p>32 numbers would not be comparable to any published row. Out of scope for an evaluation extension. | `src/gdn_lab/recall.py` (`RecallConfig.__post_init__`); `scripts/length_sweep.py` (`MAX_PAIRS = 32`) |
| RoPE curriculum 5-seed work | **Another lane's running item** (`q-hobby-repos-0301`, lane `qp-hobby0301-1652`). Not touched. | `lc-queue list --front hobby-repos`, 2026-12-31 |

The remaining non-overlapping question is the **precision of the
extrapolation tail itself**: at `eval_n=512`, the per-seed binomial SE
is ≈2.19 pt at p≈0.43 and ≈2.08 pt at p≈0.34, so the published
five-seed tail means (43.28% / 33.05%) carry a binomial contribution of
≈0.93–0.98 pt to their standard errors — the same size as the reported
across-seed SEs (0.93 / 0.87 pt). The tail's shape (decay from `p=16`
through `p=24` to `p=32`) is therefore known only at binomial-limited
precision. This registration sharpens exactly that, and nothing else.

## 3. Protocol (fixed; one run, no re-rolls)

Exactly one training run, identical to the published 4,800-step seed-0
run in every training respect; the **only** change is `--eval-n 512 →
4096` (applies to all eval lengths, as the CLI has a single eval-n).

```bash
.venv/bin/python scripts/length_sweep.py \
  --runs attn-2L --train-pairs 16 --steps 4800 --seed 0 \
  --pos-mode nope --curriculum-stages 4,8,16 \
  --eval-pairs 4,8,12,16,24,32 --eval-n 4096 \
  --csv-out results/length_sweep_attn2L_t16_4800_nope_curric4816_seed0_eval4096.csv \
  --json-out results/length_sweep_attn2L_t16_4800_nope_curric4816_seed0_eval4096.json
```

Fixed points inherited unchanged: equal curriculum spans
(1600/1600/1600), `lr=3e-3` constant, `batch=64`, `d_model=64`,
`heads=4`, eval generator seeds `1000 + n_pairs`, chance = 1/32.
No code changes are needed or permitted for this pilot
(`--eval-n` is an existing CLI argument).

Rules:

- **One run only.** Whatever it returns is reported in full, for all
  six eval lengths. No re-run for a better number, no seed change, no
  exclusion of lengths. This is a re-*measurement* at higher eval
  precision, not a re-roll: the training seed, config, and endpoint
  definitions are unchanged, and `p=16` is not an endpoint of this
  study (it is a consistency check, §4).
- If the run crashes before producing CSV/JSON, that is reported as a
  failed attempt; a retry is permitted only for an infrastructure
  failure (OOM / process kill), never for a completed run's values,
  and any retry must be disclosed in the results commit.

## 4. Endpoints and pre-registered criteria

**Primary endpoints:** `p=24` and `p=32` accuracy at `eval_n=4096`,
seed 0. Reference (published, `eval_n=512`, seed 0): 42.97% / 33.98%.

Binomial SEs (computed from the published proportions):

| Length | SE @ 512 | SE @ 4096 | Combined SE of Δ (512 vs 4096) | Consistency band \|Δ\| ≤ 2 × combined |
| --- | ---: | ---: | ---: | ---: |
| p=24 | 2.19 pt | 0.77 pt | 2.32 pt | **4.6 pt** |
| p=32 | 2.08 pt | 0.74 pt | 2.21 pt | **4.4 pt** |

(The two eval sets are drawn from the same generator-seed scheme but
at different batch sizes, so they are treated as independent samples
for this band; that is the conservative direction.)

- **Consistent:** both \|Δ\| within band → the published tail values
  stand as measured, and the 4096-eval values become the higher-
  precision seed-0 tail estimates (reported alongside, never silently
  replacing, the 512-eval values).
- **Discrepant:** either \|Δ\| exceeds its band → **stop.** No
  multi-seed follow-up; first investigate eval determinism / stream
  divergence and report the discrepancy itself as the result.
- **Consistency check (not an endpoint):** `p=16` at 4096 vs the
  published 57.03%. Training is seeded and deterministic on a given
  setup, so a large `p=16` deviation (> 4.6 pt, same construction)
  flags a reproducibility problem and also routes to "Discrepant".

**Secondary (descriptive only, no threshold):** the decay steps
`p=16 → p=24` and `p=24 → p=32` at 4096 precision, reported with
their binomial SEs.

## 5. Pre-registered follow-up rule

- If **Consistent**: queue exactly one follow-up — seeds 1, 2, 3, 4
  under this identical protocol (one run per seed, no re-rolls) — to
  recompute the five-seed `p=24` / `p=32` means with the binomial
  contribution to the mean's SE reduced to ≈0.35 pt, so the reported
  SE is dominated by genuine across-seed variance, which must then be
  reported separately from the binomial part.
- If **Discrepant**: no follow-up is queued from this document; the
  investigation result decides what, if anything, comes next.
- No 9,600-step work is authorised by this document (§2).

## 6. Reporting requirements for the executing lane

- Raw CSV/JSON committed under the exact filenames in §3, plus a
  README "Budget follow-up" addendum giving: per-length 4096-eval
  accuracies, both Δ values against the published seed-0 row, the
  band verdict per §4, and final loss.
- Every number carries its source (this registration, PR #30 /
  `6878e56`, or the new raw files). Provisional readings are labelled
  with n and source, per standing measurement-honesty rules.
