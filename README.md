<h1 align="center">🧪 gdn-lab</h1>

<p align="center">
  <img src="assets/logo.png" alt="gdn-lab logo" width="160">
</p>

<p align="center">
  A small, clean <strong>reference implementation of Gated DeltaNet (GDN)</strong> in PyTorch:<br>
  plus a controlled experiment comparing GDN against a standard attention block<br>
  on synthetic associative recall (MQAR-lite). CPU-only, readable, tested.
</p>

<p align="center">
  <a href="https://github.com/souta-lab/gdn-lab/actions/workflows/ci.yml"><img src="https://github.com/souta-lab/gdn-lab/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-blue" alt="Python >= 3.10">
  <img src="https://img.shields.io/badge/pytorch-CPU-orange" alt="PyTorch CPU">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
  <img src="https://img.shields.io/badge/tests-59%20passed-brightgreen" alt="59 tests passed">
</p>

---

## 📑 Table of Contents

- [What is GDN?](#-what-is-gdn)
- [The math implemented here](#-the-math-implemented-here)
- [How this maps to the paper](#-how-this-maps-to-the-paper)
- [Layout](#-layout)
- [Quick start](#-quick-start)
- [Chunkwise WY parallel form and CPU benchmark](#-chunkwise-wy-parallel-form-and-cpu-benchmark)
- [Experiment: GDN vs attention on associative recall](#-experiment-gdn-vs-attention-on-associative-recall)
- [Short-conv probe: do the paper's q/k/v convolutions help?](#-short-conv-probe-do-the-papers-qkv-convolutions-help)
- [Round 2: hypothesis sweep for the generalization gap](#-round-2-hypothesis-sweep-for-the-generalization-gap)
- [Round 3: sequence-length generalization](#-round-3-sequence-length-generalization)
- [Sequence-length sweep CLI and CSV dataset](#-sequence-length-sweep-cli-and-csv-dataset)
- [Limitations](#️-limitations)
- [References](#-references)

---

## 🔍 What is GDN?

**Gated DeltaNet** (Yang et al., 2024) is a linear-attention / recurrent architecture.
Instead of a softmax attention matrix, each head maintains a **matrix-valued state**
$S \in \mathbb{R}^{d_k \times d_v}$ that acts as an associative memory:

- a **delta-rule update** writes each new key–value pair by first erasing what the
  memory currently predicts for that key, then writing the correction, so repeated
  keys *overwrite* instead of accumulating;
- a **data-dependent decay gate** $\alpha_t \in (0,1)$ lets the memory forget;
- a **write-strength gate** $\beta_t \in (0,1)$ controls how aggressively each
  token rewrites the memory.

The result is a sequence mixer with $O(T)$ time and fixed-size state, which in
hybrid models (Qwen3-Next, Kimi Linear) replaces most full-attention layers.

This repo implements both the naive sequential recurrence and the chunkwise
parallel WY form in plain PyTorch, so every line can be diffed directly against
the paper's equations and checked for exact numerical equivalence.

---

## 📐 The math implemented here

Per head, per step $t$, with $q_t, k_t \in \mathbb{R}^{d_k}$ (both L2-normalized,
$q$ additionally scaled by $1/\sqrt{d_k}$), $v_t \in \mathbb{R}^{d_v}$,
and scalar gates $\alpha_t, \beta_t \in (0,1)$:

$$S_t = \alpha_t \, S_{t-1} \;+\; \beta_t \, k_t \left( v_t - \alpha_t \, S_{t-1}^{\top} k_t \right)^{\!\top},
\qquad o_t = S_t^{\top} q_t$$

The term $S_{t-1}^{\top} k_t$ is what the memory currently recalls for key $k_t$;
the update writes only the *error* against the (decayed) target $v_t$.
This delta form is algebraically identical to the paper's Householder-like form

$$S_t = \alpha_t \, S_{t-1} \left( I - \beta_t \, k_t k_t^{\top} \right) + \beta_t \, v_t k_t^{\top}$$

and a unit test proves the two forms agree to $< 10^{-10}$ in float64.

### Chunkwise parallel (WY) form

Over a chunk of $C$ tokens with cumulative decay $\gamma_i = \prod_{r=0}^{i} \alpha_r$
and $\gamma_{i,j} = \prod_{r=j+1}^{i} \alpha_r$ ($i \ge j$), defining
$u_i = \beta_i (v_i - \alpha_i S_{i-1}^{\top} k_i)$ turns the intra-chunk
dependence into a unit lower-triangular linear system $(I + M) U = \mathrm{diag}(\beta) V - \mathrm{diag}(\beta \odot \gamma) K S_{-1}$,
where $M_{i,j} = \beta_i \gamma_{i,j} (k_i^{\top} k_j)$ for $i > j$.
Solving for the WY factors $[W, \tilde{U}] = (I + M)^{-1} [\mathrm{diag}(\beta \odot \gamma) K,\; \mathrm{diag}(\beta) V]$
in parallel across all chunks via batched triangular solves reduces the sequential
loop from $T$ steps to $\lceil T / C \rceil$ chunk updates:

$$U = \tilde{U} - W S_{-1}, \qquad
O = (\mathrm{diag}(\gamma) \tilde{Q}) S_{-1} + A U, \qquad
S_{\text{end}} = \gamma_{C-1} S_{-1} + (\mathrm{diag}(\gamma_{C-1, \cdot}) K)^{\top} U$$

where $\tilde{Q} = Q / \sqrt{d_k}$ and $A_{i,j} = \gamma_{i,j} (\tilde{q}_i^{\top} k_j)$
for $i \ge j$. Unit tests verify that `gated_delta_chunkwise` matches
`gated_delta_recurrent` to $< 10^{-10}$ in float64 for both forward outputs/states
and all backward gradients across divisible and non-divisible sequence lengths.

---

## 🗺️ How this maps to the paper

| Paper component | This repo |
| --- | --- |
| Delta-rule recurrence (background) | `gated_delta_recurrent` in `src/gdn_lab/gdn.py` |
| Gating: data-dependent decay $\alpha_t$ and write strength $\beta_t$ | sigmoid projections per head in `GatedDeltaNetBlock` |
| L2-normalized $q, k$; $q$ scaled by $1/\sqrt{d_k}$ | in the block / recurrent function respectively |
| Gated output (sigmoid gate on the mixer output) | `output_gate` in `GatedDeltaNetBlock` |
| Chunkwise parallel form (WY representation) | ✅ `gated_delta_chunkwise` in `src/gdn_lab/gdn.py` (optional `chunk_size` on `GatedDeltaNetBlock`) |
| Short depthwise convolutions on $q, k, v$ | ✅ optional: `GatedDeltaNetBlock(..., conv_kernel_size=4)` (depthwise causal conv + SiLU on each projection, off by default) |
| Fused Triton kernels | ❌ out of scope |

State-update invariants are pinned down by tests: with $\beta=0$ the state is
pure decay ($\alpha^T S_0$), with $\alpha=1, \beta=0$ it is exactly unchanged,
and gradients flow to every projection.

---

## 📂 Layout

```
src/gdn_lab/
  gdn.py        # gated_delta_recurrent, gated_delta_chunkwise (WY), GatedDeltaNetBlock
  attention.py  # CausalAttentionBlock baseline (same MLP / norms)
  recall.py     # MQAR-lite data: interleaved key/value pairs + query
scripts/
  bench_chunkwise.py # CPU latency & accuracy benchmark: recurrent vs chunkwise WY
  train_recall.py    # trains both models on identical streams, prints a table + saves raw JSON/CSV
  conv_probe.py      # GDN with vs without short depthwise convs on q/k/v (MQAR-lite)
  conv_probe_table.py # recompute README table from raw outputs; Markdown render + verify() with half-up tie check
  overfit_probe.py   # can GDN memorize a fixed 256-example set? (yes, see below)
  round1_table.py    # recomputes and verifies README round-1 tables from results/round1_*.json
  round2.py          # round-2 hypothesis sweep (gate init / LR / state size / length)
  round2_table.py    # recomputes and verifies README round-2 tables from results/round2_*.json
  round3.py          # round-3 length generalization (train 8 pairs, eval 8..24 pairs)
  round3_table.py    # recomputes and verifies README round-3 + follow-up tables from results/round3*.json
  length_sweep.py    # full train x eval sequence-length sweep CLI (CSV + JSON output)
results/
  bench_chunkwise.json        # CPU recurrent vs chunkwise/WY benchmark measurements
  round1_*.{json,csv}         # 4 round-1 raw runs (recomputed by scripts/round1_table.py)
  conv_probe_k{2,4,8}_seed{0,1,2}.{json,csv} # conv_probe multi-seed raw runs
  round2_<name>.{json,csv}    # 22 round-2 raw runs (recomputed by scripts/round2_table.py)
  round3.json                 # machine-readable round-3 measurements and provenance
  round3_conv4.json           # round-3 follow-up: conv4 GDN rows + deltas vs plain GDN
  round3_conv4_nope.json      # round-3 follow-up: conv4 1L NoPE (--no-pos-emb) seeds 0-2 + aggregate
  length_sweep.csv            # flat CSV dataset (72 rows: 3 train lengths x 4 models x 6 eval lengths)
  length_sweep.json           # JSON sidecar with full sweep config and rows
  length_sweep_conv4.csv      # conv4 GDN variants sweep CSV (36 rows: 3 train lengths x 2 models x 6 eval lengths)
  length_sweep_conv4.json     # JSON sidecar for the conv4 GDN variants sweep
  length_sweep_nope.csv       # NoPE (--no-pos-emb) control sweep CSV (72 rows, same grid)
  length_sweep_conv4_nope.csv # conv4 1L NoPE sweep CSV (18 rows: 3 train lengths x 6 eval lengths)
  length_sweep_conv4_nope.json # JSON sidecar for the conv4 NoPE sweep
  length_sweep_nope_vs_abs.csv # paired NoPE vs absolute-position comparison CSV (72 rows)
  length_sweep_rope.csv        # RoPE (--pos-mode rope) full-grid sweep CSV (72 rows, same grid)
  length_sweep_rope.json       # JSON sidecar for the full-grid RoPE sweep
  length_sweep_rope_vs_abs.csv # paired RoPE vs absolute-position comparison CSV (72 rows)
  length_sweep_rope_t4.csv     # RoPE small sweep CSV from PR #23 (12 rows: attn-1L/2L, train_pairs=4)
  length_sweep_rope_t4.json    # JSON sidecar for the small RoPE sweep
  length_sweep_rope_t4_vs_abs.csv # paired small RoPE vs absolute-position comparison CSV (12 rows)
tests/
  test_gdn.py          # invariants, Householder & chunkwise WY equivalence, gradients, gates, data sanity
  test_length_sweep.py # CLI parsing, grid validation, deterministic CSV/JSON output
  test_round1.py       # round-1 raw-output coverage, save_raw, and round1_table.verify()
  test_round2.py       # round-2 raw-output coverage, save_raw, and round2_table.verify()
  test_round3.py       # round-3 length-generalization helpers and round3_table.verify()
  test_conv_probe_table.py # T02 bench_chunkwise.json consistency, T05 table format, T06 half-up tie verify
```

---

## 🚀 Quick start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'

.venv/bin/python -m pytest -q          # 59 passed
.venv/bin/python scripts/bench_chunkwise.py
.venv/bin/python scripts/train_recall.py
```

The training script is deterministic for a fixed `--seed` and finishes in
well under a minute on CPU with default settings.

---

## ⚡ Chunkwise WY parallel form and CPU benchmark

`scripts/bench_chunkwise.py` compares `gated_delta_recurrent` against
`gated_delta_chunkwise` on CPU across sequence lengths and chunk sizes
(`B=4, H=4, D=32`, `float32`, single thread, median of 10 runs after 3 warmup
runs, PyTorch `2.16.0+cpu`, saved in `results/bench_chunkwise.json`).

```bash
.venv/bin/python scripts/bench_chunkwise.py --json-out results/bench_chunkwise.json
```

| T | C | Rec fwd (ms) | Chk fwd (ms) | Fwd speedup | Rec fwd+bwd (ms) | Chk fwd+bwd (ms) | Fwd+bwd speedup | Max fp32 diff |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 | 9.08 | 1.83 | 4.97x | 78.29 | 5.38 | 14.57x | 2.68e-07 |
| 64 | 32 | 9.08 | 2.10 | 4.31x | 78.29 | 5.53 | 14.16x | 5.36e-07 |
| 64 | 64 | 9.08 | 2.22 | 4.10x | 78.29 | 7.57 | 10.34x | 1.22e-06 |
| 128 | 16 | 16.29 | 2.80 | 5.82x | 194.62 | 10.33 | 18.84x | 4.77e-07 |
| 128 | 32 | 16.29 | 3.28 | 4.96x | 194.62 | 10.09 | 19.28x | 5.96e-07 |
| 128 | 64 | 16.29 | 4.11 | 3.97x | 194.62 | 15.87 | 12.26x | 2.26e-06 |
| 256 | 16 | 62.64 | 5.80 | 10.81x | 424.32 | 32.72 | 12.97x | 2.98e-07 |
| 256 | 32 | 62.64 | 10.66 | 5.88x | 424.32 | 99.27 | 4.27x | 4.17e-07 |
| 256 | 64 | 62.64 | 13.05 | 4.80x | 424.32 | 71.83 | 5.91x | 1.67e-06 |
| 512 | 16 | 74.92 | 10.69 | 7.01x | 515.71 | 50.50 | 10.21x | 3.58e-07 |
| 512 | 32 | 74.92 | 13.05 | 5.74x | 515.71 | 46.80 | 11.02x | 4.47e-07 |
| 512 | 64 | 74.92 | 18.10 | 4.14x | 515.71 | 78.90 | 6.54x | 1.55e-06 |

- **Speedup on CPU:** Replacing $T$ sequential Python/PyTorch steps with
  $\lceil T/C \rceil$ inter-chunk matmuls and batched triangular solves yields
  4.0x to 10.8x faster forward passes and 4.3x to 19.3x faster forward+backward
  passes. `C=16` to `32` is the CPU sweet spot before the $O(C^2)$ intra-chunk
  solve dominates.
- **Numerical agreement:** Maximum absolute error against the sequential
  reference in `float32` stays between `2.7e-7` and `2.3e-6` across all tested
  sequence lengths and chunk sizes (and `< 1e-10` in `float64` in unit tests).

---

## 📊 Experiment: GDN vs attention on associative recall

**Task (MQAR-lite).** Each example interleaves 8 distinct keys with random
values (`[k1, v1, k2, v2, …, k8, v8, k_query]`) and the model must output
the value paired with the query key (32 key and 32 value classes;
chance accuracy = 3.125%). Loss is applied at the last position only.

**Setup.** Both models share the embedding, learned positional embeddings,
final norm and value head. One block each: the GDN block vs a causal-attention
block with the *same* MLP and norms. Parameter counts are within 10%
(GDN 62,056 vs attention 57,376; GDN's gate/output projections account for
the difference). Both train on identical fresh-batch streams
(AdamW, lr 3e-3, batch 64), and are evaluated on the same fixed held-out
batch of 512 examples.

### Headline run (default settings: 1 layer, 400 steps)

```bash
.venv/bin/python scripts/train_recall.py
```

| Model | Params | Final train loss | Held-out accuracy | Wall-clock |
| --- | ---: | ---: | ---: | ---: |
| GDN | 62,056 | 2.7148 | **16.60%** | ~22 s |
| Attention | 57,376 | 2.5999 | **16.41%** | ~7 s |

Both mixers land far above chance but **neither solves 8-pair recall in a
single layer** at this budget.

### Follow-up probes (same script / repo)

Each run in `scripts/train_recall.py` and `scripts/overfit_probe.py` saves
its raw output to `results/round1_*.json` / `.csv` by default (regenerated
deterministically under PyTorch `2.16.0+cpu`, 1 CPU thread), and
`.venv/bin/python scripts/round1_table.py` recomputes every Round 1 cell
above and below with half-up tie checking. All headline and 1-layer probe
cells plus 2-layer GDN and the overfit probe reproduce the original values
exactly; 2-layer attention at 1,200 steps shifts from `98.63%` (505/512) to
`100.00%` (512/512), leaving the conclusion unchanged.

| Probe | Command | GDN | Attention |
| --- | --- | ---: | ---: |
| Longer training, 1 layer | `--steps 2000` | 19.14% | 19.92% |
| Two layers, 1200 steps | `--layers 2 --steps 1200` | 18.75% | **100.00%** |
| Overfit sanity (fixed 256 examples) | `scripts/overfit_probe.py` | **100% train acc. in 60 steps** | - |

### Reading the results

- More steps barely move either 1-layer model: the plateau is structural,
  not a budget artifact.
- A second layer lets attention build the classic two-step induction
  circuit and solve the task outright. The GDN block gains nothing from
  depth here; its recall is supposed to live in the *first* layer's state.
- The overfit probe shows the delta-rule state can express and memorize
  recall perfectly when the key→value mappings repeat. Together with the
  unit-test invariants, this says the streaming gap above is about
  **generalization dynamics of the learned addressing scheme** (projections
  + gates trained from scratch on ever-fresh random pairs), not about the
  correctness of the recurrence.
- These are tiny-config results (d_model 64, head_dim 16, one seed). The
  paper's models (short convolutions, larger state, tuned schedules) are
  a different regime; nothing here contradicts them.

---

## 🌀 Short-conv probe: do the paper's q/k/v convolutions help?

The GDN paper applies short depthwise convolutions to the q, k and v
projections; this reference originally shipped without them (round 2 listed
them as an untested candidate). They are now available as an opt-in:
`GatedDeltaNetBlock(d_model, heads, conv_kernel_size=4)` adds a causal
depthwise conv (kernel width 4, one filter per channel) plus SiLU on each
of the q, k and v projection outputs, before the head split and, for q/k,
before L2 normalization. `conv_kernel_size=0` (the default) reproduces the
plain block exactly; unit tests pin the manual depthwise computation,
causality (future tokens cannot change earlier outputs), and gradient
flow through the conv weights.

`scripts/conv_probe.py` reruns the round-1 protocol (1 layer, 400 steps,
seed 0, same held-out batch of 512) with and without the convolutions:

```bash
.venv/bin/python scripts/conv_probe.py
```

| Model | Params | Final train loss | Held-out accuracy |
| --- | ---: | ---: | ---: |
| GDN (no conv) | 62,056 | 2.7148 | 16.60% |
| GDN (conv4) | 63,016 | 2.6181 | **22.46%** |

The no-conv row reproduces the round-1 headline exactly, so the comparison
is apples-to-apples. On seed 0 alone, the convolutions cost only 960 extra
parameters (+1.5%) and buy +5.86 pt held-out accuracy at 400 steps — the
first round-2 candidate that moves the needle at all — which initially looked
like a modest bump.

### Kernel-width × multi-seed follow-up (`k ∈ {2, 4, 8}`, seeds 0, 1, 2)

Replicating `scripts/conv_probe.py` across kernel widths `k ∈ {2, 4, 8}` and
fixed seeds `{0, 1, 2}` under the identical 400-step protocol (1 layer,
`d_model=64`, `heads=4`, `n_pairs=8`, batch 64, AdamW lr 3e-3, held-out 512
examples at `seed+1`, CPU 1 thread, `torch.use_deterministic_algorithms(True)`)
shows that seed 0 was unusually slow to break out of the plateau:

```bash
for k in 2 4 8; do
  for s in 0 1 2; do
    .venv/bin/python scripts/conv_probe.py --conv-kernel-size $k --seed $s
  done
done
```

Mean ± SE over the three seeds (SE = sample SD / √3; paired Δ is
`conv_k − no_conv` on each seed). Each run above now saves its raw
per-seed results to `results/conv_probe_k{k}_seed{s}.json` / `.csv`
(`scripts/conv_probe.py` writes them by default), and the table can be
recomputed from those committed raw files with
`.venv/bin/python scripts/conv_probe_table.py`. Recomputed from the raw
files, every cell reproduces the table below except the no-conv final-loss
mean, which is 2.8717 at full precision (an earlier 2.8716 came from
averaging the 4-decimal printed losses):

| Model | Params | Seed 0 | Seed 1 | Seed 2 | Final loss (mean ± SE) | Held-out (mean ± SE) | Δ vs no conv (pt) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GDN (no conv) | 62,056 | 16.60% | 15.82% | 17.38% | 2.8717 ± 0.0882 | 16.60% ± 0.45 | — |
| GDN (conv2) | 62,632 | 26.37% | 19.92% | 89.84% | 1.9766 ± 0.7055 | **45.38% ± 22.31** | +28.78 ± 21.90 |
| GDN (conv4) | 63,016 | 22.46% | 62.11% | 92.77% | 1.4719 ± 0.6528 | **59.11% ± 20.35** | +42.51 ± 20.16 |
| GDN (conv8) | 63,784 | 28.32% | 88.48% | 66.60% | 1.4148 ± 0.6143 | **61.13% ± 17.58** | +44.53 ± 17.75 |

- **Short convs beat plain GDN in all 9/9 runs.** Plain GDN stays locked in
  the 15.82–17.38% plateau on every seed (`16.60% ± 0.45`), while every
  `(kernel, seed)` conv run exceeds its paired no-conv baseline (+4.10 to
  +75.39 pt).
- **Large SE at 400 steps reflects breakout timing, not failure to learn.**
  Seed 0 is still leaving the plateau at step 400 across all three widths
  (22–28%), whereas seeds 1 and 2 already reach 62–93% for `k=4, 8` (and as
  Round 3 below shows, by 1,200 steps `conv4` solves in-distribution recall
  to ~99% on every seed).
- **Kernel-width effect (`k=2 → 4 → 8`).** Mean held-out accuracy rises
  monotonically with kernel width (`45.38% → 59.11% → 61.13%`): the biggest
  gain comes from adding even `k=2` (+28.78 pt over plain) and widening to
  `k=4` (+13.73 pt further, with 2/3 seeds breaking past 60% vs 1/3 for
  `k=2`). Widening from `k=4` to `k=8` adds only +2.02 pt on average while
  nearly doubling the conv parameter overhead (+1,728 vs +960 params), and
  all three widths overlap within their 3-seed SEs at 400 steps. Thus `k=4`
  (the paper default) already captures almost all of the mean gain here.

---

## 🔁 Round 2: hypothesis sweep for the generalization gap

Round 1 left a sharp question: why does a second layer take attention to
100.00% while GDN stays at 18.75%, when the recurrence itself is provably
correct (overfit probe: 100%)? Round 2 (`scripts/round2.py`; seed 0, the
same held-out batch of 512; at this size ±~1.7 pt is one standard
deviation) tests the four standard explanations. First, a control:
**base-2L reproduces the round-1 number exactly (18.75%)**, so the
sweep is directly comparable to round 1. Each run in `scripts/round2.py`
now saves its raw output to `results/round2_<name>.json` / `.csv` by
default, and all 22 runs are committed under `results/` (regenerated
deterministically under PyTorch `2.16.0+cpu`, 1 CPU thread).
`.venv/bin/python scripts/round2_table.py` recomputes every Round 2 cell
below (including a half-up vs half-even tie check): 21 of 22 runs
reproduce the original 2026-11-12 values exactly, while `big-attn` shifts
by 1/512 examples (`12.89%` → `12.70%`), leaving the conclusion unchanged.

### (a) Residuals + LayerNorm: already present, not the missing piece

`GatedDeltaNetBlock` is a pre-norm block: LayerNorm before the mixer and
before the MLP, with residual connections around both. Round 1's numbers
were already produced *with* residuals and norm in place, so there was
nothing to add; the gap exists in spite of them.

### (b) Gate initialisation and learning rate: refuted

| Run | Change vs base | Held-out |
| --- | --- | ---: |
| base-1L | - (α₀=β₀=0.5, lr 3e-3, 1 layer) | 16.80% |
| a95-1L | α₀=0.95 | 18.36% |
| a99-1L | α₀=0.99 | 16.41% |
| a999-1L | α₀=0.999 | 15.82% |
| a99b90-1L | α₀=0.99, β₀=0.90 | 15.23% |
| a95-lr1e3 | α₀=0.95, lr 1e-3 | 18.55% |
| a95-lr1e2 | α₀=0.95, lr 1e-2 | 18.75% |
| a99-lr1e3 | α₀=0.99, lr 1e-3 | 18.16% |
| a99-lr1e2 | α₀=0.99, lr 1e-2 | 16.99% |
| a95-2L | α₀=0.95, 2 layers | 16.41% |
| a99-2L | α₀=0.99, 2 layers | 15.82% |

Every variant lands in the same 15–19% band as the base runs; the
differences are within noise. A diagnostic explains why initialisation
cannot matter much here: after training, the learned mean decay
ᾱ ≈ 0.999–1.000 in *every* GDN run, whatever it started from. Training
saturates the decay gate to ≈1 on its own; where it starts is irrelevant
by the end.

### (c) State dimension at matched parameters: refuted

State per layer is H·d_k·d_v, so fewer heads at fixed d_model give a
larger state for almost identical parameter counts:

| Run | State/head | Total state | Params | Held-out |
| --- | ---: | ---: | ---: | ---: |
| base (h=4) | 16×16 | 1,024 | 62,056 | 16.80% |
| a99-h2-1L | 32×32 | 2,048 | 61,796 | 16.60% |
| a99-h1-1L | 64×64 | 4,096 | 61,666 | 16.99% |
| big-1L (d=128, h=4) | 32×32 | 4,096 | 230,568 | 17.38% |
| big-attn (d=128) | - | - | 213,024 | 12.70% |

2×–4× the state (and even ~4× the parameters overall) moves nothing.
(One-layer attention at d=128 also fails: for attention on this task it
is depth, not width, that matters.)

### (d) Longer training: marginal, refuted as a fix

| Run | Steps / schedule | Final loss | Held-out |
| --- | --- | ---: | ---: |
| base-cos4k (1L) | 4,000, cosine | 1.9776 | 20.51% |
| base-2L-cos4k | 4,000, cosine | 1.9464 | 19.73% |
| a99-cos4k (1L) | 4,000, cosine | 1.9961 | 17.77% |

3.3× the steps lowers the loss and buys +2–4 pt, and still lands ~78 pt
short of 2-layer attention at 1,200 steps. The plateau is not a budget
problem.

### Difficulty scaling (diagnostic)

| Pairs | 2 | 4 | 8 |
| --- | ---: | ---: | ---: |
| GDN held-out | 51.37% | 29.69–30.47% | 15.23–18.75% |

Accuracy degrades smoothly with the number of pairs instead of falling
off a capacity cliff, and the state can in principle hold 8 rank-1
writes (the overfit probe memorises fixed mappings perfectly). This is
consistent with round 1's reading: the bottleneck is the learned
addressing (which slot a fresh random key maps to, and how the query
finds it), not raw state capacity.

### Round 2 conclusion

None of the four standard knobs closes the gap: residuals/norm were
already present, and gate initialisation, learning rate, state size and
training length are all refuted above. What round 2 did *not* test
(and where the paper's models differ from this reference) is the honest
remaining candidate list: short convolutions on q/k/v, per-channel
(vector) decay instead of a scalar per head, and multi-seed statistics
(all round-2 numbers are seed 0). The gap itself survives round 2
intact.

---

## 📏 Round 3: sequence-length generalization

Round 3 (`scripts/round3.py`, raw numbers and provenance in
`results/round3.json`, `results/round3_conv4.json`, and
`results/round3_conv4_nope.json`) tests how GDN and causal attention
generalize past the training sequence length on MQAR-lite. Every table
in this section and its five follow-ups can be recomputed from those
committed raw files (with half-up tie checking) via
`.venv/bin/python scripts/round3_table.py`.

**Pre-registered setup.** Every model trains on `n_pairs=8` (sequence length
17) for 1,200 steps (AdamW, lr 3e-3, constant schedule, batch 64, `d_model=64`,
`heads=4`, `seed=0`, CPU 1 thread, `torch.use_deterministic_algorithms(True)`,
PyTorch `2.16.0+cpu`, base commit `0460746`). The learned positional table is
sized for the longest evaluation length (`max_pairs=24`, 49 positions), so
positions 17..48 remain at their random initialization during training. Each
trained model is evaluated on 512 fresh examples at `n_pairs` in
`{8, 12, 16, 24}` (sequence lengths `17, 25, 33, 49`), with generator seed
`1000 + n_pairs` (chance accuracy = 1/32 = 3.125%; binomial 1 SE at n=512 is
roughly 1.5 to 2.2 pt). One fixed-seed pass, no re-rolls.

```bash
.venv/bin/python scripts/round3.py --json-out results/round3.json
```

| Model | Params | Final train loss | p=8 (17 tok) | p=12 (25 tok) | p=16 (33 tok) | p=24 (49 tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gdn-1L` | 64,104 | 2.3010 | 17.19% | 12.30% | 10.16% | 8.79% |
| `attn-1L` | 59,424 | 2.2888 | 21.48% | 17.97% | 12.30% | 13.09% |
| `gdn-2L` | 118,768 | 2.2392 | 18.16% | 11.72% | 10.55% | 9.57% |
| `attn-2L` | 109,408 | 0.0010 | **100.00%** | **64.26%** | **45.70%** | **32.03%** |

### Reading the round-3 results

- **2-layer attention degrades sharply past train length, yet stays well ahead.**
  `attn-2L` solves the in-distribution 8-pair split (100.00%, 512/512) and drops
  to 64.26% at 12 pairs, 45.70% at 16 pairs, and 32.03% at 24 pairs. Notably,
  those numbers track the fraction of pairs inside the trained 8-pair prefix
  (`8/12 = 66.67%`, `8/16 = 50.00%`, `8/24 = 33.33%`), consistent with an
  induction circuit that relies on trained absolute positional embeddings and
  fails when the matching pair falls in the untrained positional tail.
- **GDN does not overtake attention at longer lengths here.** Both `gdn-1L` and
  `gdn-2L` start in the same 17 to 18% band seen in rounds 1 and 2 and decay
  monotonically to 8.79% and 9.57% at 24 pairs (still above 3.125% chance, but
  more than 22 pt below `attn-2L` at every length).
- **1-layer models all decay from a low baseline.** `attn-1L` drops from 21.48%
  at 8 pairs to 12.30% at 16 pairs and 13.09% at 24 pairs (the +0.78 pt tick
  from 16 to 24 is within sampling noise at n=512).
- **Scope caveat.** Because `LengthModel` keeps the repo's learned absolute
  positional table, this round measures length generalization under untrained
  tail positions rather than RoPE or no-position-embedding (NoPE) setups; a
  NoPE or relative-position control is left for a future round.

### Round 3 follow-up: conv4 GDN (same protocol)

Adding the paper's short depthwise convolutions (kernel 4 on q/k/v) to the
GDN blocks, with every other round-3 setting unchanged (train 8 pairs,
1,200 steps, seed 0, eval 512 examples at 8/12/16/24 pairs; raw numbers and
provenance in `results/round3_conv4.json`, base commit `7e30fd1`), changes
the picture completely:

| Model | Params | Final train loss | p=8 (17 tok) | p=12 (25 tok) | p=16 (33 tok) | p=24 (49 tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gdn-conv4-1L` | 65,064 | 0.0083 | **99.61%** | **92.77%** | **83.20%** | **65.04%** |
| `gdn-conv4-2L` | 120,688 | 0.0027 | **100.00%** | **97.27%** | **93.75%** | **78.71%** |

- **At the 1,200-step round-3 budget the convolutions solve the task the
  plain GDN plateaued on.** The 400-step conv probe above only reached
  22.46%; at 1,200 steps `gdn-conv4-1L` reaches 99.61% in-distribution,
  versus 17.19% for plain `gdn-1L` (+82.42 pt). The convolutions cost
  960 parameters per layer (+1.5% at 1 layer).
- **The conv gain shrinks in absolute points as eval length grows, but
  stays enormous at every length.** For 1 layer the delta over plain GDN is
  +82.42 pt at 8 pairs, +80.47 pt at 12, +73.05 pt at 16 and +56.25 pt at
  24; for 2 layers it is +81.84, +85.55, +83.20 and +69.14 pt. So the gain
  does not grow with length: both conv4 models still decay monotonically
  past the training length (99.61% → 65.04% at 1 layer), they just start
  from a solved in-distribution task instead of the plain-GDN plateau.
- **conv4 GDN also passes 2-layer attention at every length** in this
  protocol (e.g. 65.04% vs 32.03% at 24 pairs for the 1-layer conv model),
  reversing the plain-GDN ordering. One seed, one small configuration, and
  the same untrained-tail-positional caveat as round 3 proper.

### Round 3 follow-up: conv4 multi-seed (seeds 0, 1, 2)

The seed-0 rows above were replicated with training/init seeds 1 and 2
under the identical protocol (train 8 pairs, 1,200 steps, eval 512
examples at 8/12/16/24 pairs; eval generator seeds unchanged at
1000 + n_pairs; `scripts/round3.py --seed`, raw per-seed runs and the
aggregate in `results/round3_conv4.json`). Mean ± SE over the three seeds
(SE = sample SD / √3):

| Model | Final train loss | p=8 (17 tok) | p=12 (25 tok) | p=16 (33 tok) | p=24 (49 tok) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gdn-conv4-1L` | 0.0125 ± 0.0021 | **98.96% ± 0.56** | **93.88% ± 1.51** | **85.35% ± 2.76** | **67.32% ± 3.62** |
| `gdn-conv4-2L` | 0.0187 ± 0.0130 | **98.70% ± 1.30** | **92.25% ± 5.01** | **85.68% ± 6.14** | **68.23% ± 8.43** |

- **The headline survives multi-seed.** Both conv4 models solve the
  in-distribution task on every seed (p=8 ≥ 96.09% in all six runs) and
  stay far above plain GDN at every eval length, so the conv gain is not
  a seed-0 artifact.
- **The seed-0 ordering of 1L vs 2L does not survive.** Seed 0 favoured
  2 layers at every length, but seed 2's 2-layer run is the weakest of
  the six (final loss 0.0445; 51.56% at 24 pairs), and the 3-seed means
  for 1L and 2L overlap within SE at every length. At this scale the
  second layer buys no robust gain; the variance is in the 2-layer runs
  (SE up to ±8.43 pt at 24 pairs, vs ±3.62 pt for 1 layer).

### Round 3 follow-up 2: conv4 2L extended to 5 seeds (seeds 0-4)

The 2-layer conv4 model was additionally run with training/init seeds 3
and 4 under the identical protocol (`scripts/round3.py --seed {3,4}`;
eval generator seeds unchanged), extending its aggregate to n=5
(SE = sample SD / √5). The 1-layer aggregate above stays at n=3.

| Model | n | Final train loss | p=8 | p=12 | p=16 | p=24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gdn-conv4-2L` | 5 | 0.0236 ± 0.0102 | **98.91% ± 0.73** | **91.88% ± 3.01** | **84.18% ± 3.65** | **67.42% ± 4.85** |

- The extra seeds tighten the 2L error bars (p=24 SE ±8.43 pt at n=3
  → ±4.85 pt at n=5) but do not change the picture: the 2L mean at
  24 pairs (67.42%) is essentially identical to the 1L n=3 mean
  (67.32%), and the two overlap at every length. Seed 4's 2L run is
  again weak (final loss 0.0518), confirming that the 2-layer variance,
  not a mean advantage, is the robust feature at this scale.

### Round 3 follow-up 3: conv4 1L extended to 5 seeds (seeds 0-4)

The 1-layer conv4 model was additionally run with training/init seeds 3
and 4 under the identical protocol (`scripts/round3.py --seed {3,4}`;
eval generator seeds unchanged), extending its aggregate to n=5
(SE = sample SD / √5). Both conv4 models are now at n=5.

| Model | n | Final train loss | p=8 | p=12 | p=16 | p=24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gdn-conv4-1L` | 5 | 0.0227 ± 0.0085 | **98.83% ± 0.32** | **92.85% ± 1.26** | **84.30% ± 1.90** | **66.60% ± 2.04** |

- With both models at n=5 the 1L/2L comparison is symmetric, and the
  picture does not change: the 1L mean at 24 pairs (66.60%) is within
  SE of the 2L mean (67.42%), and the two overlap at every length.
  The 1L error bars are tighter than the 2L ones at every length
  (p=24 SE ±2.04 pt vs ±4.85 pt), reinforcing that the second layer
  buys variance, not accuracy, at this scale. Seed 3's 1L run has the
  weakest final loss (0.0560) yet a mid-pack p=24 accuracy (66.02%),
  so final train loss alone does not order the length generalization.

### Round 3 follow-up 4: conv4 paired-seed 1L−2L difference (seeds 0-4)

Recomputed from the existing n=5 runs in `results/round3_conv4.json`
(seed 0 in `runs`, seeds 1-4 in `per_seed_runs`; no new runs, no
re-roll): for each seed, the difference `gdn-conv4-1L` − `gdn-conv4-2L`
was taken first, then averaged over the 5 paired differences
(mean ± SE, SE = sample SD / √5). Accuracy differences are in
percentage points; a negative value means 2L scored higher on that seed
average.

| Difference (1L − 2L) | n | Final train loss | p=8 | p=12 | p=16 | p=24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| paired-seed mean ± SE | 5 | −0.0009 ± 0.0143 | −0.08 ± 0.46 | +0.98 ± 2.41 | +0.12 ± 3.04 | −0.82 ± 4.10 |

- **No paired 1L-vs-2L difference is distinguishable from zero.** Every
  mean difference is smaller in magnitude than its own SE, at every
  length and for final train loss. The unpaired n=5 aggregates already
  suggested the two models overlap; the paired analysis, which removes
  per-seed difficulty shared by both models, confirms there is no
  detectable mean advantage for the second layer at this scale.
- The per-seed differences swing widely (p=24: −13.67 pt on seed 0 to
  +10.94 pt on seed 2), so the null mean is an average of large,
  sign-changing seed effects, not evidence that the two models behave
  identically on any given seed.
### Round 3 follow-up 5: conv4 1L with NoPE (no positional embedding)

`scripts/round3.py` now accepts `--no-pos-emb` (the same NoPE control
option as `scripts/length_sweep.py`): the learned absolute positional
table is dropped entirely, so the model sees token embeddings only.
The 1-layer conv4 model was run with training/init seeds 0, 1 and 2
under the otherwise identical round-3 protocol (train 8 pairs, 1,200
steps, eval 512 examples at 8/12/16/24 pairs, eval generator seeds
unchanged at 1000 + n_pairs; raw per-seed runs and the aggregate in
`results/round3_conv4_nope.json`). Mean ± SE over the three seeds
(SE = sample SD / √3):

| Model | Params | Final train loss | p=8 (17 tok) | p=12 (25 tok) | p=16 (33 tok) | p=24 (49 tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gdn-conv4-1L` (NoPE) | 61,928 | 0.0620 ± 0.0305 | **99.28% ± 0.46** | **96.16% ± 0.52** | **89.84% ± 2.20** | **73.63% ± 1.86** |
| `gdn-conv4-1L` (abs, n=5) | 65,064 | 0.0227 ± 0.0085 | **98.83% ± 0.32** | **92.85% ± 1.26** | **84.30% ± 1.90** | **66.60% ± 2.04** |

Per-seed NoPE rows:

| Run | Final train loss | p=8 | p=12 | p=16 | p=24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| seed 0 | 0.0090 | 99.41% | 96.68% | 92.77% | 76.95% |
| seed 1 | 0.1147 | 98.44% | 95.12% | 85.55% | 70.51% |
| seed 2 | 0.0623 | 100.00% | 96.68% | 91.21% | 73.44% |

- **Removing the positional table does not hurt the conv4 model; it
  helps, and the help grows with eval length.** Against the abs-position
  5-seed means the NoPE 3-seed means are +0.46 pt at 8 pairs, +3.31 pt
  at 12, +5.55 pt at 16 and +7.03 pt at 24 pairs. The untrained tail
  positions of the learned table (positions ≥ 17 stay at random init
  during training) act as noise at longer eval lengths; with NoPE the
  short convolutions supply the local order information on their own.
- **So the conv gain is not the conv substituting for position
  embeddings.** The conv4 advantage over plain GDN survives — and
  improves — with no positional table at all, which points at the
  local-mixing/addressing mechanism itself rather than a positional
  crutch. (Caveat: NoPE here is n=3 against abs n=5, and the NoPE final
  train losses are higher and more variable across seeds, 0.0090 to
  0.1147, while its eval accuracies are uniformly high.)

---

## 📈 Sequence-length sweep CLI and CSV dataset

**Rounding convention (all tables).** Percentages in the tables in
this README are rounded half-up to two decimal places (final losses
to four); an exact `.xx5` tie always rounds up. This convention was
adopted to unify four five-seed boundary cells that previously mixed
half-up and half-even (`53.125`, `28.125`, `40.625`, `30.625`), and a
follow-up audit of every remaining table extended it to six more
cells that had used half-even: `28.125` in the main sweep table
(`gdn-2L`, train 8, p=4), the `-3.125` pt delta for `gdn-1L` at
train 4, p=4, `90.625` in the RoPE sweep and 3-way comparison tables
(`attn-2L`, train 4, p=12), and `53.125` in the two curriculum tables
(`attn-2L` NoPE 8->16, p=12).

`scripts/length_sweep.py` generalizes Round 3 into a full train-length by
eval-length sweep CLI with flat CSV output (`results/length_sweep.csv`, 72
rows) and an optional JSON sidecar (`results/length_sweep.json`).

**Pre-registered sweep.** Every model (`gdn-1L`, `attn-1L`, `gdn-2L`,
`attn-2L`) is trained once per `train_pairs` in `{4, 8, 16}` (sequence lengths
`9, 17, 33`) for 600 steps (AdamW, lr 3e-3, constant schedule, batch 64,
`d_model=64`, `heads=4`, `seed=0`, CPU 1 thread per run,
`torch.use_deterministic_algorithms(True)`, PyTorch `2.16.0+cpu`, base commit
`f4da14d`), with the positional table sized for `max_pairs=32` (65 positions).
Each trained model is evaluated on 512 fresh examples at `eval_pairs` in
`{4, 8, 12, 16, 24, 32}` (sequence lengths `9, 17, 25, 33, 49, 65`, generator
seed `1000 + eval_pairs`; chance = 3.125%).

```bash
.venv/bin/python scripts/length_sweep.py --jobs 4 \
  --csv-out results/length_sweep.csv --json-out results/length_sweep.json
```

Pass `--no-pos-emb` to run the NoPE (no positional embedding) control mode, and
optionally `--compare-with` / `--compare-out` to emit a side-by-side CSV against
an absolute-position baseline:

```bash
.venv/bin/python scripts/length_sweep.py --no-pos-emb --jobs 4 \
  --csv-out results/length_sweep_nope.csv \
  --compare-with results/length_sweep.csv \
  --compare-out results/length_sweep_nope_vs_abs.csv
```

| Train pairs | Model | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 (9 tok) | `gdn-1L` | 1.7878 | 28.52% | 14.65% | 10.74% | 10.55% | 6.84% | 6.64% |
| 4 (9 tok) | `attn-1L` | 1.6823 | 26.95% | 19.73% | 16.80% | 11.91% | 11.91% | 7.62% |
| 4 (9 tok) | `gdn-2L` | 1.5136 | 27.93% | 15.43% | 8.98% | 9.77% | 7.23% | 5.86% |
| 4 (9 tok) | `attn-2L` | 0.0069 | **99.80%** | **46.48%** | **33.20%** | **20.70%** | **16.99%** | **16.21%** |
| 8 (17 tok) | `gdn-1L` | 2.8449 | 29.10% | 19.73% | 12.30% | 10.55% | 7.62% | 7.23% |
| 8 (17 tok) | `attn-1L` | 2.4745 | 29.10% | 22.66% | 16.99% | 13.28% | 12.11% | 7.62% |
| 8 (17 tok) | `gdn-2L` | 2.5685 | 28.13% | 16.99% | 13.09% | 10.94% | 7.23% | 7.81% |
| 8 (17 tok) | `attn-2L` | 1.6822 | **70.31%** | **52.54%** | **33.40%** | **23.44%** | **15.43%** | **14.26%** |
| 16 (33 tok) | `gdn-1L` | 3.2873 | 22.66% | 15.43% | 11.52% | 8.59% | 7.42% | 6.64% |
| 16 (33 tok) | `attn-1L` | 2.7287 | 29.10% | **19.53%** | **14.84%** | **14.84%** | **10.35%** | **9.57%** |
| 16 (33 tok) | `gdn-2L` | 3.3588 | 12.50% | 12.89% | 10.35% | 6.84% | 8.01% | 8.79% |
| 16 (33 tok) | `attn-2L` | 3.0823 | **31.05%** | 14.84% | 10.74% | 10.94% | 6.84% | 5.08% |

### Reading the sweep

- **Short training (`train_pairs=4`)**: `attn-2L` solves in-distribution recall
  within 600 steps (99.80%, loss 0.0069) and decays roughly as the trained
  prefix fraction past `p=4`, staying ahead of all other models through `p=32`
  (16.21%).
- **Medium training (`train_pairs=8`)**: at 600 steps `attn-2L` is mid-climb
  (52.54% at `p=8`, 70.31% at `p=4`, vs 100.00% at 1,200 steps in Round 3) and
  still leads every eval length.
- **Longer training (`train_pairs=16`)**: at the fixed 600-step budget, neither
  `attn-2L` nor GDN breaks out of the low-accuracy regime (loss > 3.0 for
  `attn-2L`, `gdn-1L`, and `gdn-2L`); `attn-1L` holds the highest accuracy at
  `p>=8` (14.84% at `p=16`, 9.57% at `p=32`), while `gdn-2L` trails `attn-1L`
  but edges past `attn-2L` at `p=24` and `p=32` (8.01% / 8.79% vs 6.84% /
  5.08%).

### NoPE control sweep (`--no-pos-emb`) and comparison vs absolute positions

To test how much of the length-generalization drop comes from untrained
absolute positional embeddings in the tail, the same 72-row grid (`seed=0`,
600 steps, 512 eval examples per length, base commit `f0bc7d0`) was run with
`--no-pos-emb` (`results/length_sweep_nope.csv`) and paired against
`results/length_sweep.csv` (`results/length_sweep_nope_vs_abs.csv`).

| Train pairs | Model | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 (9 tok) | `gdn-1L` | 1.6179 | 25.39% | 16.21% | 11.72% | 9.18% | 8.40% | 6.64% |
| 4 (9 tok) | `attn-1L` | 1.6962 | 26.56% | 18.95% | 16.02% | 13.09% | 13.48% | 7.62% |
| 4 (9 tok) | `gdn-2L` | 1.6544 | 25.39% | 14.84% | 11.72% | 10.16% | 8.20% | 6.45% |
| 4 (9 tok) | `attn-2L` | 0.4381 | **84.77%** | **58.79%** | **44.34%** | **29.10%** | **21.88%** | **19.14%** |
| 8 (17 tok) | `gdn-1L` | 2.8530 | 29.10% | 18.16% | 15.04% | 9.38% | 8.59% | 7.62% |
| 8 (17 tok) | `attn-1L` | 2.5612 | 27.73% | 19.34% | 13.28% | 12.89% | 11.13% | 8.01% |
| 8 (17 tok) | `gdn-2L` | 2.6508 | 27.73% | 16.99% | 10.55% | 10.74% | 7.81% | 5.27% |
| 8 (17 tok) | `attn-2L` | 1.4964 | **83.01%** | **55.47%** | **41.60%** | **30.08%** | **21.09%** | **16.41%** |
| 16 (33 tok) | `gdn-1L` | 3.4202 | 10.55% | 10.35% | 6.84% | 7.03% | 6.84% | 6.45% |
| 16 (33 tok) | `attn-1L` | 3.0338 | 26.17% | **16.60%** | **14.26%** | **12.30%** | **9.18%** | **9.38%** |
| 16 (33 tok) | `gdn-2L` | 3.3940 | 9.57% | 12.30% | 9.96% | 8.01% | 5.66% | 6.45% |
| 16 (33 tok) | `attn-2L` | 3.0603 | **27.73%** | **16.60%** | 9.96% | 9.96% | 8.59% | 7.42% |

#### Delta vs absolute positional embeddings (NoPE − Abs, percentage points)

| Train pairs | Model | Δp=4 | Δp=8 | Δp=12 | Δp=16 | Δp=24 | Δp=32 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `gdn-1L` | -3.13 | +1.56 | +0.98 | -1.37 | +1.56 | +0.00 |
| 4 | `attn-1L` | -0.39 | -0.78 | -0.78 | +1.17 | +1.56 | +0.00 |
| 4 | `gdn-2L` | -2.54 | -0.59 | +2.73 | +0.39 | +0.98 | +0.59 |
| 4 | `attn-2L` | -15.04 | +12.30 | +11.13 | +8.40 | +4.88 | +2.93 |
| 8 | `gdn-1L` | +0.00 | -1.56 | +2.73 | -1.17 | +0.98 | +0.39 |
| 8 | `attn-1L` | -1.37 | -3.32 | -3.71 | -0.39 | -0.98 | +0.39 |
| 8 | `gdn-2L` | -0.39 | +0.00 | -2.54 | -0.20 | +0.59 | -2.54 |
| 8 | `attn-2L` | +12.70 | +2.93 | +8.20 | +6.64 | +5.66 | +2.15 |
| 16 | `gdn-1L` | -12.11 | -5.08 | -4.69 | -1.56 | -0.59 | -0.20 |
| 16 | `attn-1L` | -2.93 | -2.93 | -0.59 | -2.54 | -1.17 | -0.20 |
| 16 | `gdn-2L` | -2.93 | -0.59 | -0.39 | +1.17 | -2.34 | -2.34 |
| 16 | `attn-2L` | -3.32 | +1.76 | -0.78 | -0.98 | +1.76 | +2.34 |

- **2-layer attention benefits strongly from NoPE on length extrapolation.**
  At `train_pairs=4`, NoPE converges slightly slower in-distribution at 600
  steps (`p=4`: 84.77% vs 99.80%, −15.04 pt) yet outperforms absolute
  positions at every longer eval length (+12.30 pt at `p=8`, +11.13 pt at
  `p=12`, +8.40 pt at `p=16`, +4.88 pt at `p=24`, +2.93 pt at `p=32`). At
  `train_pairs=8`, NoPE beats absolute positions at all six eval lengths
  (+2.15 to +12.70 pt). This confirms that untrained tail positional embeddings
  were a substantial drag on `attn-2L` extrapolation in Round 3 and the
  baseline sweep.
- **GDN's plateau is unchanged by removing positional embeddings.** Both
  `gdn-1L` and `gdn-2L` at `train_pairs=4` and `8` stay within ~±3 pt of their
  absolute-position baselines (consistent with sampling noise at `n=512`), and
  still trail `attn-2L` at every length. At `train_pairs=16`, all four models
  remain in the low-accuracy regime at 600 steps (loss > 3.0), with `gdn-1L`
  dropping further at short eval lengths (−12.11 pt at `p=4`).

### Conv4 variants (`gdn-conv4-1L` / `gdn-conv4-2L`)

Round 3 showed the short depthwise convolution (`conv_kernel_size=4` on
q/k/v) lifting GDN at a fixed train length. The same two variants are now
part of this sweep's `RUNS` (so they are included in `--runs all`, which
raises the default sweep from 12 to 18 runs) and were run on the identical
grid as the plain models above (`seed=0`, 600 steps, 512 eval examples per
length; `results/length_sweep_conv4.csv`, 36 rows, with the per-model
`conv_kernel_size` recorded in the JSON sidecar). Note the training streams
differ from the plain runs (model initialization differs), so only the eval
data is paired between the conv4 and plain rows.

| Train pairs | Model | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 (9 tok) | `gdn-conv4-1L` | 0.0244 | 100.00% | 87.70% | 72.07% | 60.74% | 43.36% | 33.40% |
| 4 (9 tok) | `gdn-conv4-2L` | 0.0038 | 100.00% | 91.41% | 79.49% | 66.99% | 46.09% | 32.81% |
| 8 (17 tok) | `gdn-conv4-1L` | 0.1003 | 99.22% | 96.29% | 86.72% | 74.22% | 53.71% | 41.21% |
| 8 (17 tok) | `gdn-conv4-2L` | 0.2124 | 99.80% | 98.05% | 86.91% | 74.22% | 56.25% | 47.85% |
| 16 (33 tok) | `gdn-conv4-1L` | 0.2528 | 100.00% | 99.80% | 97.66% | 92.77% | 74.22% | 60.55% |
| 16 (33 tok) | `gdn-conv4-2L` | 0.7066 | 99.61% | 94.73% | 89.26% | 81.45% | 65.43% | 58.79% |

#### Delta vs plain GDN (conv4 − plain, percentage points)

| Train pairs | Model | Δp=4 | Δp=8 | Δp=12 | Δp=16 | Δp=24 | Δp=32 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `gdn-conv4-1L` | +71.48 | +73.05 | +61.33 | +50.20 | +36.52 | +26.76 |
| 4 | `gdn-conv4-2L` | +72.07 | +75.98 | +70.51 | +57.23 | +38.87 | +26.95 |
| 8 | `gdn-conv4-1L` | +70.12 | +76.56 | +74.41 | +63.67 | +46.09 | +33.98 |
| 8 | `gdn-conv4-2L` | +71.68 | +81.05 | +73.83 | +63.28 | +49.02 | +40.04 |
| 16 | `gdn-conv4-1L` | +77.34 | +84.38 | +86.13 | +84.18 | +66.80 | +53.91 |
| 16 | `gdn-conv4-2L` | +87.11 | +81.84 | +78.91 | +74.61 | +57.42 | +50.00 |

- **Conv4 beats plain GDN in all 36 cells** (+26.76 to +87.11 pt). The gap
  is largest at `train_pairs=16`, where plain GDN stays in the unconverged
  regime at 600 steps (final loss ≈ 3.29–3.36) while conv4 reaches loss
  0.25–0.71 and 58.79–60.55% even at `p=32` — the conv advantage grows with
  train length rather than shrinking.
- **The conv effect is already present at the shortest training**
  (`train_pairs=4`): +26.76 pt or more at every eval length, so it is not an
  artifact of longer training streams.
- Parameter cost is minimal: 66,088 (`gdn-conv4-1L`, +960 vs plain 1L) and
  121,712 (`gdn-conv4-2L`, +1,920 vs plain 2L).

### Conv4 × NoPE mechanism check (`gdn-conv4-1L`, `--no-pos-emb`)

Pre-registered follow-up (PREREG-next-conv4-mechanism, 2026-12-29): is the
conv4 advantage mainly the convolution substituting for positional
information, or an improvement of the addressing mechanism itself? The
identical grid was run for `gdn-conv4-1L` only with `--no-pos-emb`
(`seed=0`, 600 steps, 512 eval examples per length;
`results/length_sweep_conv4_nope.csv`, 18 rows, 61,928 params).
Pre-fixed criterion: the mean of (conv4-NoPE − plain-abs) over the
`train_pairs=16`, `eval_pairs<=16` cells decides — below +20 pt means
position substitution is primary, +50 pt or more means the addressing
mechanism is primary, in between means both.

| Train pairs | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 (9 tok) | 0.0758 | 99.02% | 84.18% | 64.06% | 55.08% | 37.30% | 31.05% |
| 8 (17 tok) | 0.2192 | 99.80% | 95.90% | 86.91% | 76.76% | 60.16% | 49.22% |
| 16 (33 tok) | 3.1901 | 20.90% | 16.41% | 11.52% | 12.89% | 6.45% | 9.77% |

- **Formal verdict (pre-registered criterion): position substitution is
  primary.** The key cells average **+0.88 pt** (−1.76 / +0.98 / 0.00 /
  +4.30 pt at p=4/8/12/16), far below the +20 pt threshold: at
  `train_pairs=16` the entire conv4 advantage over plain GDN disappears
  when the positional table is removed.
- **But the disappearance is a convergence collapse, not a gradual
  shrink.** At `train_pairs=16`, conv4-NoPE stays in the unconverged
  regime (final loss 3.19, like plain GDN's ≈3.29) while conv4 with
  absolute positions reaches loss 0.25 and 92.77–100% at `p<=16`
  (−79 to −86 pt vs conv4-abs). The positional table is what lets conv4
  escape the unconverged regime at the longest training length.
- **At shorter training lengths the picture reverses.** At
  `train_pairs=4` and `8`, conv4-NoPE retains almost the full conv4
  advantage over plain-abs (mean +48.79 and +63.70 pt across eval
  lengths; within −8.01 to +8.01 pt of conv4-abs per cell), consistent
  with the Round 3 NoPE result (train 8, 1200 steps). So conv4 does not
  need positional embeddings at short/medium lengths — the interaction
  is specific to `train_pairs=16` at 600 steps, and the registered
  1200-step train16 follow-up is needed to separate "position is
  required" from "NoPE just converges slower at train16".

### RoPE control sweep (`--pos-mode rope`, full 72-row grid)

`--pos-mode` selects the position scheme (`abs` default, `nope`, `rope`;
`--no-pos-emb` remains as the NoPE alias). In `rope` mode the learned table
is dropped and rotary embeddings are applied to the q/k projections of the
attention blocks (base 10000, no added parameters; GDN blocks run table-free,
as in NoPE). Following the initial `train_pairs=4` probe
(`results/length_sweep_rope_t4.csv`), the full 72-row grid (`gdn-1L`,
`attn-1L`, `gdn-2L`, `attn-2L` × `train_pairs` in `{4, 8, 16}` × `eval_pairs`
in `{4, 8, 12, 16, 24, 32}`, `seed=0`, 600 steps, 512 eval examples per
length) was run under the exact same protocol as the abs and NoPE grids
(`results/length_sweep_rope.csv`, `results/length_sweep_rope.json`,
`results/length_sweep_rope_vs_abs.csv`):

```bash
.venv/bin/python scripts/length_sweep.py --pos-mode rope \
  --runs gdn-1L,attn-1L,gdn-2L,attn-2L --jobs 4 \
  --csv-out results/length_sweep_rope.csv \
  --json-out results/length_sweep_rope.json \
  --compare-with results/length_sweep.csv \
  --compare-out results/length_sweep_rope_vs_abs.csv
```

| Train pairs | Model | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 (9 tok) | `gdn-1L` | 1.6179 | 25.39% | 16.21% | 11.72% | 9.18% | 8.40% | 6.64% |
| 4 (9 tok) | `attn-1L` | 1.6923 | 26.76% | 19.14% | 16.99% | 13.09% | 13.67% | 9.38% |
| 4 (9 tok) | `gdn-2L` | 1.6544 | 25.39% | 14.84% | 11.72% | 10.16% | 8.20% | 6.45% |
| 4 (9 tok) | `attn-2L` | 0.0022 | **100.00%** | **99.80%** | **90.63%** | **78.32%** | **50.39%** | **35.74%** |
| 8 (17 tok) | `gdn-1L` | 2.8530 | 29.10% | 18.16% | 15.04% | 9.38% | 8.59% | 7.62% |
| 8 (17 tok) | `attn-1L` | 2.6016 | 28.32% | 19.14% | 15.04% | 11.72% | 10.94% | 9.38% |
| 8 (17 tok) | `gdn-2L` | 2.6508 | 27.73% | 16.99% | 10.55% | 10.74% | 7.81% | 5.27% |
| 8 (17 tok) | `attn-2L` | 0.0049 | **100.00%** | **100.00%** | **88.87%** | **73.44%** | **45.70%** | **35.74%** |
| 16 (33 tok) | `gdn-1L` | 3.4202 | 10.55% | 10.35% | 6.84% | 7.03% | 6.84% | 6.45% |
| 16 (33 tok) | `attn-1L` | 2.9621 | **26.17%** | **19.14%** | **12.30%** | **11.72%** | **10.55%** | **8.40%** |
| 16 (33 tok) | `gdn-2L` | 3.3940 | 9.57% | 12.30% | 9.96% | 8.01% | 5.66% | 6.45% |
| 16 (33 tok) | `attn-2L` | 3.0405 | 25.59% | 16.41% | 11.33% | 9.96% | 8.59% | 5.86% |

#### 3-way position-encoding comparison (`abs` vs `NoPE` vs `RoPE`, attention models)

GDN blocks run table-free in both `nope` and `rope` modes (so all 36 GDN
accuracy cells in `results/length_sweep_rope.csv` match
`results/length_sweep_nope.csv` identically). The table below compares the
three position modes on `attn-1L` and `attn-2L` across all three training
lengths:

| Train pairs | Model | Mode | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 (9 tok) | `attn-1L` | abs | 1.6823 | 26.95% | 19.73% | 16.80% | 11.91% | 11.91% | 7.62% |
| 4 (9 tok) | `attn-1L` | NoPE | 1.6962 | 26.56% | 18.95% | 16.02% | 13.09% | 13.48% | 7.62% |
| 4 (9 tok) | `attn-1L` | RoPE | 1.6923 | 26.76% | 19.14% | 16.99% | 13.09% | 13.67% | 9.38% |
| 4 (9 tok) | `attn-2L` | abs | 0.0069 | 99.80% | 46.48% | 33.20% | 20.70% | 16.99% | 16.21% |
| 4 (9 tok) | `attn-2L` | NoPE | 0.4381 | 84.77% | 58.79% | 44.34% | 29.10% | 21.88% | 19.14% |
| 4 (9 tok) | `attn-2L` | RoPE | 0.0022 | **100.00%** | **99.80%** | **90.63%** | **78.32%** | **50.39%** | **35.74%** |
| 8 (17 tok) | `attn-1L` | abs | 2.4745 | 29.10% | 22.66% | 16.99% | 13.28% | 12.11% | 7.62% |
| 8 (17 tok) | `attn-1L` | NoPE | 2.5612 | 27.73% | 19.34% | 13.28% | 12.89% | 11.13% | 8.01% |
| 8 (17 tok) | `attn-1L` | RoPE | 2.6016 | 28.32% | 19.14% | 15.04% | 11.72% | 10.94% | 9.38% |
| 8 (17 tok) | `attn-2L` | abs | 1.6822 | 70.31% | 52.54% | 33.40% | 23.44% | 15.43% | 14.26% |
| 8 (17 tok) | `attn-2L` | NoPE | 1.4964 | 83.01% | 55.47% | 41.60% | 30.08% | 21.09% | 16.41% |
| 8 (17 tok) | `attn-2L` | RoPE | 0.0049 | **100.00%** | **100.00%** | **88.87%** | **73.44%** | **45.70%** | **35.74%** |
| 16 (33 tok) | `attn-1L` | abs | 2.7287 | 29.10% | 19.53% | 14.84% | 14.84% | 10.35% | 9.57% |
| 16 (33 tok) | `attn-1L` | NoPE | 3.0338 | 26.17% | 16.60% | 14.26% | 12.30% | 9.18% | 9.38% |
| 16 (33 tok) | `attn-1L` | RoPE | 2.9621 | 26.17% | 19.14% | 12.30% | 11.72% | 10.55% | 8.40% |
| 16 (33 tok) | `attn-2L` | abs | 3.0823 | 31.05% | 14.84% | 10.74% | 10.94% | 6.84% | 5.08% |
| 16 (33 tok) | `attn-2L` | NoPE | 3.0603 | 27.73% | 16.60% | 9.96% | 9.96% | 8.59% | 7.42% |
| 16 (33 tok) | `attn-2L` | RoPE | 3.0405 | 25.59% | 16.41% | 11.33% | 9.96% | 8.59% | 5.86% |

- **RoPE is the strongest position scheme for 2-layer attention at both
  `train_pairs=4` and `train_pairs=8`.** At `train_pairs=4`, RoPE solves
  in-distribution recall without NoPE's convergence cost (loss 0.0022,
  `p=4` 100.00%) and beats abs/NoPE at every longer eval length (+19.53 pt
  vs abs and +16.60 pt vs NoPE at `p=32`). At `train_pairs=8`, the gap
  widens further: while abs (loss 1.6822, `p=8` 52.54%) and NoPE (loss
  1.4964, `p=8` 55.47%) are still mid-climb at 600 steps, RoPE already
  converges (loss 0.0049, `p=4`/`p=8` 100.00%) and reaches 88.87% at
  `p=12`, 73.44% at `p=16`, 45.70% at `p=24`, and 35.74% at `p=32`
  (+21.48 pt vs abs, +19.34 pt vs NoPE at `p=32`).
- **At `train_pairs=16` (600 steps), RoPE does not escape the unconverged
  regime.** `attn-2L` RoPE stays at loss 3.0405 (`p=16` 9.96%, `p=32`
  5.86%), indistinguishable from abs (loss 3.0823, `p=32` 5.08%) and NoPE
  (loss 3.0603, `p=32` 7.42%). Relative positions accelerate induction
  convergence at short/medium lengths, but at 33-token training sequences
  600 steps remain insufficient for 2-layer attention under all three
  schemes (tested directly at 1,200 steps below).
- **1-layer attention and plain GDN are unaffected by RoPE.** Across all
  three training lengths, `attn-1L` stays within ±3.5 pt of abs and NoPE in
  every cell, and `gdn-1L`/`gdn-2L` run table-free and reproduce their NoPE
  accuracies identically across all 36 cells.

#### `train_pairs=16` 1,200-step follow-up (`attn-2L`: `abs` / `NoPE` / `RoPE`)

To distinguish a simple 2× step-budget shortfall from an optimization barrier
at `train_pairs=16` (33 tokens), `attn-2L` was re-run for **1,200 steps**
under all three position modes with every other hyperparameter fixed
(`seed=0`, `eval_n=512`, `lr=3e-3`, constant schedule, `batch=64`,
`d_model=64`, `heads=4`, 1 CPU thread, deterministic algorithms; raw CSV/JSON
and vs-abs comparisons in `results/length_sweep_attn2L_t16_1200_{abs,nope,rope}.{csv,json}`
and `results/length_sweep_attn2L_t16_1200_{nope,rope}_vs_abs.csv`):

```bash
for mode in abs nope rope; do
  .venv/bin/python scripts/length_sweep.py --pos-mode "$mode" \
    --runs attn-2L --train-pairs 16 --steps 1200 --seed 0 --eval-n 512 \
    --csv-out "results/length_sweep_attn2L_t16_1200_${mode}.csv" \
    --json-out "results/length_sweep_attn2L_t16_1200_${mode}.json"
done
```

| Mode | Steps | Params | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `abs` | 600 | 110,432 | 3.0823 | 31.05% | 14.84% | 10.74% | 10.94% | 6.84% | 5.08% |
| `abs` | 1,200 | 110,432 | 2.8079 | 31.45% | 20.51% | 11.72% | 12.70% | 8.59% | 4.49% |
| `NoPE` | 600 | 106,272 | 3.0603 | 27.73% | 16.60% | 9.96% | 9.96% | 8.59% | 7.42% |
| `NoPE` | 1,200 | 106,272 | 2.9435 | 29.88% | 17.38% | 12.50% | 11.33% | 7.42% | 9.18% |
| `RoPE` | 600 | 106,272 | 3.0405 | 25.59% | 16.41% | 11.33% | 9.96% | 8.59% | 5.86% |
| `RoPE` | 1,200 | 106,272 | 2.8014 | 29.88% | 19.34% | 13.87% | 11.91% | 11.72% | 7.81% |

- **Verdict: optimization barrier, not a 2× step-budget shortfall.** Doubling
  the step budget from 600 to 1,200 does not break `attn-2L` out of the
  unconverged plateau under any of the three position modes. `RoPE` final loss
  moves only from `3.0405` to `2.8014` (−0.2391), with `p=16` moving from
  `9.96%` to `11.91%` (+1.95 pt) and `p=32` from `5.86%` to `7.81%` (+1.95 pt).
  `abs` (`loss 3.0823 → 2.8079`, `p=16 10.94% → 12.70%`) and `NoPE` (`loss
  3.0603 → 2.9435`, `p=16 9.96% → 11.33%`) stay on the same flat trajectory.
- **No position scheme separates at 1,200 steps.** Across all six eval lengths,
  `RoPE − abs` stays within `−1.56` to `+3.32 pt` (`p=16`: `−0.78 pt`), and
  `NoPE − abs` within `−3.13` to `+4.69 pt` (`p=16`: `−1.37 pt`) — all three
  remain clustered in the low-accuracy regime, in sharp contrast to
  `train_pairs=8` (where `RoPE` already converged to 100.00% by 600 steps and
  `abs` reached 100.00% by 1,200 steps in Round 3) and to `gdn-conv4-1L`
  (abs, 600 steps: `p=16` 92.77%, `p=32` 60.55%).
- **Scope caveat.** This rules out "just needs 1,200 steps" under the fixed
  `seed=0`, `lr=3e-3` constant-schedule configuration. The routes left open
  at the time are covered by the follow-ups below: warmup + cosine changes
  nothing material and a length curriculum from `train_pairs=4/8` breaks
  the barrier completely, both at the same 1,200 steps (barrier dissection
  and curriculum generality below). A much longer budget for this direct
  (non-curriculum) RoPE arm itself was not run; the budget axis was
  instead explored on the `NoPE` 4→8→16 curriculum arm, where doublings
  to 2,400 and 4,800 steps move the plateau modestly but a third doubling
  to 9,600 steps saturates at seed 0 (Δ −0.39 pt vs the paired 4,800-step
  seed-0 run, inside the pre-registered no-signal band; see the budget
  follow-up and Limitations below). "Just try 2,400–4,000 steps" is
  therefore no longer the open frontier this caveat originally implied.

#### Barrier dissection: LR schedule vs length curriculum (`attn-2L` RoPE, 1,200 steps)

The two candidate escape routes left open above were run at the **same
1,200-step budget**, `seed=0`, `eval_n=512`, `lr=3e-3`, `batch=64`
(raw CSV/JSON in
`results/length_sweep_attn2L_t16_1200_rope_{warmcos,curric}.{csv,json}`):

- **(a) Warmup + cosine**: `--lr-schedule warmup-cosine --warmup-steps 100`
  (linear warmup over 100 steps, cosine decay to 0 over the remaining 1,100).
- **(b) Length curriculum**: `--curriculum-from 8` — constant LR, first 600
  steps at `train_pairs=8`, then 600 steps at `train_pairs=16` (single data
  stream, `seed=0` throughout; only `n_pairs` changes at step 600).

```bash
.venv/bin/python scripts/length_sweep.py --pos-mode rope \
  --runs attn-2L --train-pairs 16 --steps 1200 --seed 0 --eval-n 512 \
  --lr-schedule warmup-cosine --warmup-steps 100 \
  --csv-out results/length_sweep_attn2L_t16_1200_rope_warmcos.csv \
  --json-out results/length_sweep_attn2L_t16_1200_rope_warmcos.json
.venv/bin/python scripts/length_sweep.py --pos-mode rope \
  --runs attn-2L --train-pairs 16 --steps 1200 --seed 0 --eval-n 512 \
  --curriculum-from 8 \
  --csv-out results/length_sweep_attn2L_t16_1200_rope_curric.csv \
  --json-out results/length_sweep_attn2L_t16_1200_rope_curric.json
```

| Arm | Steps | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| constant (0273 baseline; mean ± SE, n=5) | 1,200 | 2.8612 ± 0.0370 | 27.62% ± 0.91 | 18.48% ± 0.52 | 12.27% ± 0.57 | 11.52% ± 0.86 | 8.95% ± 0.89 | 6.60% ± 0.48 |
| (a) warmup + cosine | 1,200 | 2.7883 | 27.54% | 22.66% | 15.23% | 11.52% | 11.52% | 5.66% |
| (b) curriculum 8→16 | 1,200 | **0.0011** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **99.22%** | **96.48%** |

- **Verdict: the barrier is a length-entry problem, not an LR-schedule
  problem.** Warmup + cosine changes nothing material (final loss `2.7883`
  vs `2.8014` constant; `p=16` `11.52%` vs `11.91%`, −0.39 pt) — the model
  stays on the same unconverged plateau. The length curriculum breaks the
  barrier completely within the identical step budget: final loss drops to
  `0.0011`, accuracy is 100.00% at every eval length up to the trained
  `p=16`, and it generalizes beyond the training length (`p=24` 99.22%,
  `p=32` 96.48%). Entering training at the length the model can already
  solve (`train_pairs=8` converges to 100% — see the sweep above) and only
  then extending to 16 pairs is sufficient; no extra steps, no schedule
  tuning.
- **Scope caveat.** Single seed (`seed=0`) for the curriculum arm as
  originally run, one curriculum shape (8→16, switch at step 600) and
  one warmup length (100). The warmup+cosine arm was later replicated
  across seeds 0, 1, 2, 3, 4, and the constant baseline arm was also
  replicated across the same five seeds, its row above now being the
  five-seed mean ± SE — see the follow-ups below.
  Whether a 4→16
  curriculum, a later switch point, or warmup+cosine *combined* with the
  curriculum changes the picture — and whether the same curriculum unlocks
  `abs`/`NoPE` at `train_pairs=16` — is covered by the follow-up below.

#### Curriculum generality: `abs` / `NoPE` at 8→16, and RoPE at 4→16 (1,200 steps)

The two open questions above were run at the **same 1,200-step budget**,
`seed=0`, `eval_n=512`, `lr=3e-3` constant, `batch=64` (raw CSV/JSON in
`results/length_sweep_attn2L_t16_1200_{abs,nope}_curric816.{csv,json}` and
`results/length_sweep_attn2L_t16_1200_rope_curric416.{csv,json}`):

- **(a) Position-scheme generality**: `--curriculum-from 8` applied to
  `abs` and `NoPE` (600 steps at `train_pairs=8`, then 600 at 16).
- **(b) Starting-length sensitivity**: `--curriculum-from 4` applied to
  `RoPE` (600 steps at `train_pairs=4`, then 600 at 16).

```bash
for mode in abs nope; do
  .venv/bin/python scripts/length_sweep.py --pos-mode "$mode" \
    --runs attn-2L --train-pairs 16 --steps 1200 --seed 0 --eval-n 512 \
    --curriculum-from 8 \
    --csv-out "results/length_sweep_attn2L_t16_1200_${mode}_curric816.csv" \
    --json-out "results/length_sweep_attn2L_t16_1200_${mode}_curric816.json"
done
.venv/bin/python scripts/length_sweep.py --pos-mode rope \
  --runs attn-2L --train-pairs 16 --steps 1200 --seed 0 --eval-n 512 \
  --curriculum-from 4 \
  --csv-out results/length_sweep_attn2L_t16_1200_rope_curric416.csv \
  --json-out results/length_sweep_attn2L_t16_1200_rope_curric416.json
```

| Arm | Steps | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `abs` constant (baseline; mean ± SE, n=5) | 1,200 | 2.8781 ± 0.0687 | 28.09% ± 1.34 | 18.48% ± 0.90 | 12.42% ± 0.41 | 10.90% ± 0.80 | 7.66% ± 0.55 | 5.94% ± 0.53 |
| `abs` curriculum 8→16 | 1,200 | **0.0739** | **99.80%** | **99.61%** | **95.51%** | **99.80%** | 67.77% | 49.61% |
| `NoPE` constant (baseline; mean ± SE, n=5) | 1,200 | 2.9475 ± 0.0191 | 27.11% ± 0.86 | 16.68% ± 0.40 | 12.62% ± 0.58 | 11.17% ± 0.91 | 8.87% ± 0.66 | 7.11% ± 0.61 |
| `NoPE` curriculum 8→16 | 1,200 | 1.5772 | 86.91% | 64.45% | 53.13% | 40.04% | 30.08% | 26.95% |
| `RoPE` curriculum 8→16 | 1,200 | **0.0011** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **99.22%** | **96.48%** |
| `RoPE` curriculum 4→16 | 1,200 | **0.0005** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **97.66%** | **91.21%** |

- **Verdict (a): the curriculum escape is not position-scheme independent —
  it is graded by scheme.** `abs` escapes in-distribution: final loss
  `2.8079 → 0.0739` and `p=16` `12.70% → 99.80%`, but unlike RoPE it does
  not carry the solution beyond the trained length (`p=24` 67.77%,
  `p=32` 49.61% vs RoPE's 99.22% / 96.48%). `NoPE` only partially escapes:
  loss `2.9435 → 1.5772` and `p=16` `11.33% → 40.04%` (+28.71 pt) — a large
  move off the plateau, but nowhere near solved at the same budget. So the
  barrier itself (a length-entry problem) is shared across schemes, while
  the completeness of the curriculum escape depends on the position scheme:
  full for RoPE, in-distribution-only for `abs`, partial for `NoPE`.
- **Verdict (b): RoPE is insensitive to the starting length.** Starting
  the curriculum at `train_pairs=4` instead of 8 changes nothing material:
  final loss `0.0005` (vs `0.0011` for 8→16), 100.00% at every eval length
  up to `p=16`, and near-identical extrapolation (`p=24` 97.66%,
  `p=32` 91.21%). What matters is entering below the barrier length and
  extending once, not which solvable length the curriculum starts from.
- **Scope caveat.** Switch fixed at step 600 (half the budget) for
  all three arms. Every arm in this section was later replicated
  across seeds 0, 1, 2, 3, 4 — the `RoPE` 8→16, `NoPE` 8→16 and
  `abs` 8→16 arms, and the `RoPE` 4→16 arm — and the `abs` and
  `NoPE` constant baseline rows above are now also the five-seed
  mean ± SE — see the follow-ups below. Whether a longer second phase or a
  multi-stage curriculum (e.g. 4→8→16) completes the `NoPE` escape, and
  whether `abs` extrapolation improves with a different switch point, is
  not covered here.

#### Multi-seed follow-up: `NoPE` 8→16 across seeds 0, 1, 2, 3, 4 (1,200 steps)

The `NoPE` 8→16 seed-0 run above was replicated with training/init
seeds 1, 2, 3 and 4 under the identical protocol (only `--seed`
changed; eval generator seeds unchanged at `1000 + n_pairs`, one run
per seed, no re-rolls; seed 0 is the original run in
`results/length_sweep_attn2L_t16_1200_nope_curric816.{csv,json}`, the
replications are in
`results/length_sweep_attn2L_t16_1200_nope_curric816_seed{1,2,3,4}.{csv,json}`).
Mean ± SE over the five seeds (SE = sample SD / √5):

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.5772 | 86.91% | 64.45% | 53.13% | 40.04% | 30.08% | 26.95% |
| 1 | 2.4168 | 76.76% | 58.59% | 43.55% | 29.88% | 25.98% | 17.58% |
| 2 | 2.1900 | 86.33% | 62.50% | 50.39% | 39.65% | 30.08% | 24.02% |
| 3 | 2.5399 | 64.84% | 45.90% | 34.96% | 24.22% | 20.70% | 17.77% |
| 4 | 2.0401 | 83.01% | 56.84% | 42.38% | 30.47% | 26.37% | 21.29% |
| **Mean ± SE (n=5)** | **2.1528 ± 0.1681** | **79.57% ± 4.10** | **57.66% ± 3.24** | **44.88% ± 3.20** | **32.85% ± 3.06** | **26.64% ± 1.72** | **21.52% ± 1.81** |

- **The partial escape holds across seeds, but the arm is noisy.**
  `p=16` averages 32.85% — far above the constant baseline (11.33%,
  seed 0) and far below solved — yet the seed-to-seed spread is wide
  (24.22–40.04%, sample SD 6.84 pt), driven by the low seeds 1 and 3
  (29.88% and 24.22%). Extending the replication from three to five
  seeds lowered the mean by 3.67 pt and widened the SD, so the
  single-switch arm's seed dependence is, if anything, stronger than
  the three-seed numbers suggested.
- **Staging still beats single-switch, and both arms are now at
  five seeds.** In the three-seed means the gap was +7.62 pt in
  favour of the multi-stage arm (44.14% vs 36.52% above). With both
  arms extended to five seeds — multi-stage 43.28% ± 1.20 SE vs
  single-switch 32.85% ± 3.06 SE (five-seed replication of this
  section's arm) — the gap is +10.43 pt with SE_diff 3.29 pt (see the multi-stage
  follow-up below), so the direction survives replication while the
  size of the gap carries the single-switch arm's wide spread.

#### Multi-seed follow-up: `abs` 8→16 across seeds 0, 1, 2, 3, 4 (1,200 steps)

The `abs` 8→16 seed-0 run above was replicated with training/init
seeds 1, 2, 3 and 4 under the identical protocol (only `--seed`
changed; eval generator seeds unchanged at `1000 + n_pairs`, one run
per seed, no re-rolls; raw CSV/JSON in
`results/length_sweep_attn2L_t16_1200_abs_curric816_seed{1,2,3,4}.{csv,json}`).
Mean ± SE over the five seeds (SE = sample SD / √5):

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0739 | 99.80% | 99.61% | 95.51% | 99.80% | 67.77% | 49.61% |
| 1 | 0.0056 | 100.00% | 100.00% | 96.88% | 99.80% | 65.43% | 48.63% |
| 2 | 0.0083 | 100.00% | 97.07% | 99.41% | 99.61% | 64.45% | 48.83% |
| 3 | 0.1207 | 98.44% | 98.05% | 95.12% | 98.05% | 64.26% | 47.07% |
| 4 | 2.7921 | 25.78% | 19.34% | 14.45% | 10.94% | 8.98% | 5.66% |
| **Mean ± SE (n=5)** | **0.6001 ± 0.5484** | **84.80% ± 14.76** | **82.81% ± 15.88** | **80.27% ± 16.47** | **81.64% ± 17.68** | **54.18% ± 11.32** | **39.96% ± 8.58** |

- **The escape is bimodal across seeds: 4 of 5 seeds escape, one
  does not escape at all.** Seeds 0–3 reproduce the seed-0 escape
  tightly (`p=16` 98.05–99.80%, final loss 0.0056–0.1207), but
  seed 4 stays on the unconverged plateau (final loss 2.7921,
  `p=16` 10.94% — at the constant-baseline level of 12.70%). The
  five-seed mean (`p=16` 81.64% ± 17.68 SE, sample SD 39.53 pt)
  therefore averages two regimes rather than describing a typical
  run; the median `p=16` is 99.61%. The three-seed interim numbers
  (seeds 0, 1, 2: `p=16` 99.74% ± 0.07 SE) understated this risk:
  at this budget the `abs` curriculum escape is usual but not
  guaranteed.
- **Among the escaping seeds, extrapolation stays at the seed-0
  level.** Seeds 0–3 give `p=24` 64.26–67.77% and `p=32`
  47.07–49.61%, so the in-distribution-only profile — full escape
  at the trained length, no carry beyond it — holds for every seed
  that escapes; seed 4 extrapolates at plateau level (8.98% /
  5.66%), as expected for a run that never escaped.

#### Multi-seed follow-up: `NoPE` constant-LR baseline across seeds 0, 1, 2, 3, 4 (1,200 steps)

The constant-LR baseline of the curriculum-generality table above was
replicated with training/init seeds 1, 2, 3 and 4 under the identical
protocol (only `--seed` changed; `--lr-schedule constant`, eval
generator seeds unchanged at `1000 + n_pairs`, one run per seed, no
re-rolls; seed 0 is the original run in
`results/length_sweep_attn2L_t16_1200_nope.{csv,json}`, the
replications are in
`results/length_sweep_attn2L_t16_1200_nope_seed{1,2,3,4}.{csv,json}`).
Mean ± SE over the five seeds (SE = sample SD / √5):

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.9435 | 29.88% | 17.38% | 12.50% | 11.33% | 7.42% | 9.18% |
| 1 | 2.9561 | 28.13% | 15.43% | 14.06% | 9.38% | 10.55% | 6.25% |
| 2 | 2.9078 | 25.39% | 17.19% | 13.09% | 14.45% | 10.35% | 6.84% |
| 3 | 2.9152 | 26.76% | 17.38% | 12.89% | 11.13% | 7.81% | 7.62% |
| 4 | 3.0150 | 25.39% | 16.02% | 10.55% | 9.57% | 8.20% | 5.66% |
| **Mean ± SE (n=5)** | **2.9475 ± 0.0191** | **27.11% ± 0.86** | **16.68% ± 0.40** | **12.62% ± 0.58** | **11.17% ± 0.91** | **8.87% ± 0.66** | **7.11% ± 0.61** |

- **No seed escapes — the `NoPE` baseline is a plateau, seed by
  seed.** All five seeds stay unconverged: final losses
  2.9078–3.0150 (mean 2.9475 ± 0.0191 SE) and `p=16` 9.38–14.45%
  (mean 11.17% ± 0.91 SE). The curriculum-generality table's `NoPE`
  constant row is now this five-seed mean ± SE, so the baseline the
  `NoPE` curriculum arms are compared against rests on five seeds,
  as do the curriculum arms themselves.
- **The contrast with the curriculum arms is not a seed artifact.**
  The `NoPE` 8→16 curriculum arm averages `p=16` 32.85% ± 3.06 SE
  across the same five seeds against the constant baseline's
  11.17% ± 0.91 SE — a gap of +21.68 pt — and the multi-stage
  4→8→16 arm averages 43.28% ± 1.20 SE. The baseline's tight spread
  (sample SD 2.04 pt at `p=16`) shows the plateau is the stable
  outcome of constant-LR training at this length, not a seed-0
  accident; seed 0 (`p=16` 11.33%) in fact sits almost exactly on
  the five-seed mean, so the single-seed table neither flattered nor
  understated this baseline.

#### Multi-seed follow-up: `abs` constant-LR baseline across seeds 0, 1, 2, 3, 4 (1,200 steps)

The constant-LR baseline of the curriculum-generality table above was
replicated with training/init seeds 1, 2, 3 and 4 under the identical
protocol (only `--seed` changed; `--lr-schedule constant`, eval
generator seeds unchanged at `1000 + n_pairs`, one run per seed, no
re-rolls; seed 0 is the original run in
`results/length_sweep_attn2L_t16_1200_abs.{csv,json}`, the
replications are in
`results/length_sweep_attn2L_t16_1200_abs_seed{1,2,3,4}.{csv,json}` —
first produced in commit `1fcca3c` and carried over verbatim here,
not re-run). Mean ± SE over the five seeds (SE = sample SD / √5):

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.8079 | 31.45% | 20.51% | 11.72% | 12.70% | 8.59% | 4.49% |
| 1 | 3.0249 | 27.73% | 17.77% | 13.67% | 9.57% | 6.64% | 6.25% |
| 2 | 2.8154 | 26.37% | 17.77% | 12.70% | 12.70% | 8.79% | 4.88% |
| 3 | 3.0499 | 30.66% | 15.82% | 11.33% | 10.74% | 6.05% | 7.03% |
| 4 | 2.6925 | 24.22% | 20.51% | 12.70% | 8.79% | 8.20% | 7.03% |
| **Mean ± SE (n=5)** | **2.8781 ± 0.0687** | **28.09% ± 1.34** | **18.48% ± 0.90** | **12.42% ± 0.41** | **10.90% ± 0.80** | **7.66% ± 0.55** | **5.94% ± 0.53** |

- **No seed escapes — the `abs` baseline is a plateau, seed by
  seed.** All five seeds stay unconverged: final losses
  2.6925–3.0499 (mean 2.8781 ± 0.0687 SE) and `p=16` 8.79–12.70%
  (mean 10.90% ± 0.80 SE). The curriculum-generality table's `abs`
  constant row is now this five-seed mean ± SE, so the baseline the
  `abs` curriculum arm is compared against rests on five seeds, as
  does the curriculum arm itself.
- **The contrast with the curriculum arm is not a seed artifact.**
  The `abs` 8→16 curriculum arm averages `p=16` 81.64% ± 17.68 SE
  across the same five seeds (bimodal: 4/5 escape, seed 4 does not)
  against the constant baseline's uniform 10.90% ± 0.80 SE — a gap
  of +70.74 pt. The baseline's tight spread (sample SD 1.78 pt at
  `p=16`) shows the plateau is the stable outcome of constant-LR
  training at this length, not a seed-0 accident. Seed 0 in fact
  sat at the favourable end of the baseline range (`p=16` 12.70%,
  the joint highest), so the single-seed table slightly flattered
  the baseline.

#### Multi-seed follow-up: `RoPE` constant-LR baseline across seeds 0, 1, 2, 3, 4 (1,200 steps)

The constant-LR baseline of the barrier-dissection table above was
replicated with training/init seeds 1, 2, 3 and 4 under the identical
protocol (only `--seed` changed; `--lr-schedule constant`, eval
generator seeds unchanged at `1000 + n_pairs`, one run per seed, no
re-rolls; seed 0 is the original run in
`results/length_sweep_attn2L_t16_1200_rope.{csv,json}`, the
replications are in
`results/length_sweep_attn2L_t16_1200_rope_seed{1,2,3,4}.{csv,json}`).
Mean ± SE over the five seeds (SE = sample SD / √5):

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.8014 | 29.88% | 19.34% | 13.87% | 11.91% | 11.72% | 7.81% |
| 1 | 2.9857 | 28.32% | 16.80% | 12.50% | 8.40% | 7.03% | 5.08% |
| 2 | 2.7924 | 28.91% | 19.53% | 12.70% | 12.11% | 10.35% | 6.45% |
| 3 | 2.8209 | 25.20% | 17.77% | 11.91% | 13.67% | 7.62% | 6.25% |
| 4 | 2.9056 | 25.78% | 18.95% | 10.35% | 11.52% | 8.01% | 7.42% |
| **Mean ± SE (n=5)** | **2.8612 ± 0.0370** | **27.62% ± 0.91** | **18.48% ± 0.52** | **12.27% ± 0.57** | **11.52% ± 0.86** | **8.95% ± 0.89** | **6.60% ± 0.48** |

- **No seed escapes — the `RoPE` baseline is a plateau, seed by
  seed.** All five seeds stay unconverged: final losses
  2.7924–2.9857 (mean 2.8612 ± 0.0370 SE) and `p=16` 8.40–13.67%
  (mean 11.52% ± 0.86 SE). The barrier-dissection table's constant
  row is now this five-seed mean ± SE, so the baseline the `RoPE`
  curriculum arms are compared against rests on five seeds, as do
  the curriculum arms themselves.
- **The contrast with the curriculum arms is not a seed artifact.**
  The `RoPE` 8→16 curriculum arm averages `p=16` 99.69% ± 0.31 SE
  across the same five seeds against the constant baseline's
  11.52% ± 0.86 SE — a gap of +88.17 pt — and the 4→16 arm averages
  100.00% ± 0.00 SE at `p=16`. The baseline's spread (sample SD
  1.93 pt at `p=16`) shows the plateau is the stable outcome of
  constant-LR training at this length, not a seed-0 accident; seed 0
  (`p=16` 11.91%) sits close to the five-seed mean, so the
  single-seed table neither flattered nor understated this
  baseline. With the `abs` follow-up above, all three constant-LR
  baselines in this section (`abs`, `NoPE` and `RoPE`) are at five
  seeds.

#### Multi-seed follow-up: `RoPE` 8→16 across seeds 0, 1, 2, 3, 4 (1,200 steps)

The `RoPE` 8→16 seed-0 run above was replicated with training/init
seeds 1, 2, 3 and 4 under the identical protocol (only `--seed`
changed; eval generator seeds unchanged at `1000 + n_pairs`, one run
per seed, no re-rolls; seed 0 is the original run in
`results/length_sweep_attn2L_t16_1200_rope_curric.{csv,json}`, the
replications are in
`results/length_sweep_attn2L_t16_1200_rope_curric816_seed{1,2,3,4}.{csv,json}`).
Mean ± SE over the five seeds (SE = sample SD / √5):

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0011 | 100.00% | 100.00% | 100.00% | 100.00% | 99.22% | 96.48% |
| 1 | 0.0009 | 100.00% | 100.00% | 100.00% | 100.00% | 99.41% | 90.43% |
| 2 | 0.0219 | 100.00% | 100.00% | 100.00% | 100.00% | 98.83% | 90.04% |
| 3 | 0.0556 | 98.24% | 98.83% | 97.46% | 98.44% | 95.90% | 89.84% |
| 4 | 0.0013 | 100.00% | 100.00% | 100.00% | 100.00% | 98.63% | 87.11% |
| **Mean ± SE (n=5)** | **0.0161 ± 0.0107** | **99.65% ± 0.35** | **99.77% ± 0.23** | **99.49% ± 0.51** | **99.69% ± 0.31** | **98.40% ± 0.64** | **90.78% ± 1.54** |

- **All five seeds escape — the RoPE escape is not a single-seed
  artifact.** Every seed reaches `p=16` 98.44–100.00% (mean 99.69% ±
  0.31 SE, sample SD 0.70 pt), in contrast to the `abs` arm above,
  where one of five seeds stayed on the plateau. Final losses stay
  low for all seeds (0.0009–0.0556); the two higher-loss seeds (2 and
  3) still solve the trained length, so loss spread does not map to
  an escape/no-escape split here.
- **Extrapolation is strong for every seed, but seed 0 was the best
  extrapolator.** `p=24` averages 98.40% ± 0.64 SE (range
  95.90–99.41%) and `p=32` 90.78% ± 1.54 SE (range 87.11–96.48%):
  the carry beyond the trained length holds across seeds, while the
  single-seed `p=32` figure (96.48%) sits at the top of the range
  and overstates the typical run by ~5.7 pt. With this follow-up,
  all three 8→16 arms (`abs`, `NoPE`, `RoPE`) are at five seeds.

#### Multi-seed follow-up: `RoPE` warmup+cosine across seeds 0, 1, 2, 3, 4 (1,200 steps)

The warmup+cosine arm (a) of the barrier-dissection section above was
replicated with training/init seeds 1, 2, 3 and 4 under the identical
protocol (only `--seed` changed; `--lr-schedule warmup-cosine
--warmup-steps 100`, eval generator seeds unchanged at
`1000 + n_pairs`, one run per seed, no re-rolls; seed 0 is the original
run in `results/length_sweep_attn2L_t16_1200_rope_warmcos.{csv,json}`,
the replications are in
`results/length_sweep_attn2L_t16_1200_rope_warmcos_seed{1,2,3,4}.{csv,json}`).
Mean ± SE over the five seeds (SE = sample SD / √5):

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.7883 | 27.54% | 22.66% | 15.23% | 11.52% | 11.52% | 5.66% |
| 1 | 2.8419 | 26.37% | 22.07% | 16.02% | 16.80% | 11.91% | 8.79% |
| 2 | 2.9608 | 28.71% | 20.70% | 16.21% | 14.45% | 11.91% | 9.57% |
| 3 | 2.9812 | 27.34% | 23.05% | 12.89% | 15.04% | 8.59% | 5.86% |
| 4 | 2.9514 | 24.61% | 16.21% | 12.11% | 12.70% | 9.18% | 9.18% |
| **Mean ± SE (n=5)** | **2.9047 ± 0.0379** | **26.91% ± 0.69** | **20.94% ± 1.25** | **14.49% ± 0.84** | **14.10% ± 0.92** | **10.63% ± 0.72** | **7.81% ± 0.85** |

- **No seed escapes — the negative verdict on LR-schedule tuning is
  seed-robust.** All five seeds stay on the same unconverged plateau:
  final losses 2.7883–2.9812 (mean 2.9047 ± 0.0379 SE) and `p=16`
  11.52–16.80% (mean 14.10% ± 0.92 SE), nowhere near the curriculum
  arms' 100.00% at the trained length. Warmup+cosine is not a
  near-miss that a luckier seed would rescue; the barrier is a
  length-entry problem across seeds, not just for seed 0.
- **Seed 0 was, if anything, the flattering run for loss and the
  pessimistic one for accuracy.** It has the lowest final loss of the
  five (2.7883) yet the lowest `p=16` (11.52%, vs the 14.10% mean) —
  within the plateau the loss and accuracy orderings do not even
  agree, which is what an unconverged regime looks like. The
  single-seed comparison against constant LR (`p=16` −0.39 pt)
  understates the typical warmcos `p=16` by ~2.6 pt, but no reading
  of the five seeds changes the conclusion. With this follow-up, the
  warmup+cosine arm is also at five seeds; what remains single-shape
  is the warmup length (100) and the schedule family itself.

#### Multi-seed follow-up: `RoPE` 4→16 across seeds 0, 1, 2, 3, 4 (1,200 steps)

The `RoPE` 4→16 seed-0 run above was replicated with training/init
seeds 1, 2, 3 and 4 under the identical protocol (only `--seed`
changed; eval generator seeds unchanged at `1000 + n_pairs`, one run
per seed, no re-rolls; seed 0 is the original run in
`results/length_sweep_attn2L_t16_1200_rope_curric416.{csv,json}`, the
replications are in
`results/length_sweep_attn2L_t16_1200_rope_curric416_seed{1,2,3,4}.{csv,json}`).
Mean ± SE over the five seeds (SE = sample SD / √5):

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0005 | 100.00% | 100.00% | 100.00% | 100.00% | 97.66% | 91.21% |
| 1 | 0.0006 | 100.00% | 100.00% | 100.00% | 100.00% | 99.80% | 97.66% |
| 2 | 0.0019 | 100.00% | 99.80% | 99.80% | 100.00% | 97.27% | 85.94% |
| 3 | 0.0007 | 100.00% | 100.00% | 100.00% | 100.00% | 99.41% | 97.27% |
| 4 | 0.0006 | 100.00% | 100.00% | 100.00% | 100.00% | 98.63% | 91.41% |
| **Mean ± SE (n=5)** | **0.0009 ± 0.0003** | **100.00% ± 0.00** | **99.96% ± 0.04** | **99.96% ± 0.04** | **100.00% ± 0.00** | **98.55% ± 0.49** | **92.70% ± 2.18** |

- **All five seeds escape completely — verdict (b) holds across
  seeds, not just for seed 0.** Every seed reaches `p=16` at exactly
  100.00% (mean 100.00% ± 0.00 SE) with final losses in a tight
  0.0005–0.0019 band — tighter than the 8→16 arm above (losses
  0.0009–0.0556, `p=16` 99.69% ± 0.31 SE). The starting-length
  insensitivity is therefore a property of the arm, not of the one
  seed originally run.
- **Extrapolation matches the 8→16 arm, with seed 0 mid-range this
  time.** `p=24` averages 98.55% ± 0.49 SE (range 97.27–99.80%)
  and `p=32` 92.70% ± 2.18 SE (range 85.94–97.66%), comparable to
  8→16 (98.40% ± 0.64 / 90.78% ± 1.54). Seed 2 is the weakest
  extrapolator (`p=32` 85.94%) despite solving the trained length
  exactly, and the single-seed `p=32` figure (91.21%) sits near the
  middle of the range rather than at its top. With this follow-up,
  every curriculum arm in this section is at five seeds.

#### Multi-stage curriculum: does 4→8→16 complete the `NoPE` escape? (1,200 steps)

The open question above is now answered for the multi-stage shape.
`length_sweep` gained `--curriculum-stages` (equal step spans per stage;
final stage must equal `--train-pairs`), and `attn-2L` `NoPE` was run as
**4→8→16** (400 steps per stage) at the **same 1,200-step budget**,
`seed=0`, `eval_n=512`, `lr=3e-3` constant, `batch=64` (raw CSV/JSON in
`results/length_sweep_attn2L_t16_1200_nope_curric4816.{csv,json}`):

```bash
.venv/bin/python scripts/length_sweep.py --pos-mode nope \
  --runs attn-2L --train-pairs 16 --steps 1200 --seed 0 --eval-n 512 \
  --curriculum-stages 4,8,16 \
  --csv-out results/length_sweep_attn2L_t16_1200_nope_curric4816.csv \
  --json-out results/length_sweep_attn2L_t16_1200_nope_curric4816.json
```

| Arm | Steps | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NoPE` constant (baseline) | 1,200 | 2.9435 | 29.88% | 17.38% | 12.50% | 11.33% | 7.42% | 9.18% |
| `NoPE` curriculum 8→16 | 1,200 | 1.5772 | 86.91% | 64.45% | 53.13% | 40.04% | 30.08% | 26.95% |
| `NoPE` curriculum 4→8→16 | 1,200 | 1.8355 | **90.43%** | **73.05%** | **57.62%** | **44.14%** | **37.89%** | **27.73%** |

- **Verdict: no — the multi-stage curriculum does not complete the
  `NoPE` escape.** It improves accuracy at *every* eval length over the
  single-switch 8→16 arm (`p=16` 40.04% → 44.14%, +4.10 pt; `p=24`
  30.08% → 37.89%, +7.81 pt; `p=8` 64.45% → 73.05%), so staging the
  entry helps monotonically — but `p=16` at 44.14% remains nowhere near
  solved (cf. `abs` 99.80%, `RoPE` 100.00% at the same budget). The
  partial escape deepens; the barrier is not broken.
- **Loss caveat.** The 4→8→16 final loss (1.8355) is *higher* than the
  8→16 arm (1.5772) even though every accuracy is better: the final
  stage gets only 400 of the 1,200 steps at `train_pairs=16` (vs 600),
  and final loss is measured on the training length, so the two losses
  are not directly comparable as solution quality. Accuracy at the
  trained length is the cleaner cross-arm comparison here.
- **Scope caveat.** Equal spans (400/400/400) only at this budget.
  Unequal spans (e.g. a longer final stage) and staging combined with
  a larger step budget are covered by the budget follow-up below. The
  seed question is covered by the follow-up below.

#### Multi-seed follow-up: 4→8→16 across seeds 0, 1, 2, 3, 4 (1,200 steps)

The seed-0 run above was replicated with training/init seeds 1, 2, 3
and 4 under the identical protocol (only `--seed` changed; eval
generator seeds unchanged at `1000 + n_pairs`, one run per seed, no
re-rolls; raw CSV/JSON in
`results/length_sweep_attn2L_t16_1200_nope_curric4816_seed{1,2,3,4}.{csv,json}`).
Mean ± SE over the five seeds (SE = sample SD / √5):

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.8355 | 90.43% | 73.05% | 57.62% | 44.14% | 37.89% | 27.73% |
| 1 | 1.7241 | 90.82% | 71.48% | 56.05% | 42.38% | 32.62% | 25.98% |
| 2 | 2.0100 | 91.41% | 67.97% | 53.71% | 45.90% | 33.20% | 26.95% |
| 3 | 1.8090 | 89.45% | 70.31% | 55.27% | 44.92% | 31.05% | 24.02% |
| 4 | 2.1359 | 86.72% | 66.41% | 49.41% | 39.06% | 31.45% | 26.76% |
| **Mean ± SE (n=5)** | **1.9029 ± 0.0745** | **89.77% ± 0.83** | **69.84% ± 1.19** | **54.41% ± 1.40** | **43.28% ± 1.20** | **33.24% ± 1.23** | **26.29% ± 0.63** |

- **The headline is seed-robust.** `p=16` stays in a narrow band
  (39.06–45.90%, sample SD 2.69 pt) across all five seeds, far below
  solved (`abs` 99.80%, `RoPE` 100.00% at the same budget). The
  verdict — multi-stage staging plateaus around 43% and does not
  complete the `NoPE` escape — is not a single-seed artifact.
- **Both arms at five seeds: staging beats single-switch, and the
  direction is statistically solid.** The single-switch 8→16 arm's
  five-seed mean is 32.85% ± 3.06 SE (n=5), so the gap is
  **+10.43 pt** in favour of the multi-stage arm (43.28% ± 1.20 SE).
  With SE_diff = √(1.20² + 3.06²) = 3.29 pt, the gap is 3.17× its
  standard error and the approximate 95% interval (+3.99 to
  +16.87 pt) excludes zero. The direction is firm; the size of the
  gap should be read as roughly +10.4 ± 6.4 pt, since the
  single-switch arm remains the noisy one (sample SD 6.84 pt).

#### Budget follow-up: 4→8→16 at 2,400 steps across seeds 0, 1, 2, 3, 4

Two questions left open by the scope caveat above were tested under
pre-registered protocols (one run per seed, no re-rolls; raw CSV/JSON
in `results/length_sweep_attn2L_t16_2400_nope_curric4816*` and
`results/length_sweep_attn2L_t16_1200_nope_curric4816_w123.*`):

- **Unequal spans (seed-0 pilot).** Stage weights 1,2,3 at 1,200 steps
  (spans 200/400/600, final stage 1.5× the baseline) gave `p=16`
  43.75% vs the seed-0 baseline 44.14% (Δ −0.39 pt): lengthening the
  final stage does **not** move the plateau.
- **Larger step budget (five seeds).** Doubling the budget to 2,400
  steps with equal spans (800/800/800), replicated across seeds
  1, 2, 3, 4 under the identical protocol:

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.8546 | 94.34% | 83.59% | 67.77% | 51.95% | 39.06% | 30.86% |
| 1 | 1.4710 | 92.58% | 77.93% | 67.77% | 49.61% | 39.06% | 31.05% |
| 2 | 1.6476 | 91.99% | 71.88% | 61.52% | 48.05% | 37.11% | 31.05% |
| 3 | 1.1904 | 93.36% | 75.20% | 64.45% | 44.92% | 36.33% | 28.71% |
| 4 | 1.4691 | 92.58% | 75.59% | 58.79% | 48.44% | 40.63% | 31.45% |
| **Mean ± SE (n=5)** | **1.5265 ± 0.1099** | **92.97% ± 0.41** | **76.84% ± 1.95** | **64.06% ± 1.76** | **48.59% ± 1.14** | **38.44% ± 0.77** | **30.63% ± 0.49** |

- **Verdict: the doubled budget moves the plateau, modestly.** The
  five-seed `p=16` mean is 48.59% ± 1.14 SE, i.e. D = +5.31 pt over
  the 1,200-step plateau (43.28% ± 1.20 SE), and the approximate 95%
  interval for the 2,400-step mean (46.35–50.84%) lies entirely above
  43.28% — both pre-registered criteria for "the plateau moved" are
  met. The gain is real but small: at 48.59% the arm remains far from
  solved (`abs` 99.80%, `RoPE` 100.00% at 1,200 steps), so a larger
  budget deepens the partial escape rather than breaking the barrier.
- **Second doubling (seed-0 pilot, 4,800 steps).** Doubling the budget
  again to 4,800 steps with equal spans (1600/1600/1600), run once for
  seed 0 under the same pre-registered protocol (no re-rolls; raw
  CSV/JSON in `results/length_sweep_attn2L_t16_4800_nope_curric4816_seed0.*`),
  gave final loss 1.5750 and `p=16` 57.03% (p=4 97.27%, p=8 85.55%,
  p=12 69.73%, p=24 42.97%, p=32 33.98%). Against the paired 2,400-step
  seed-0 value of 51.95% (identical eval seeds), Δ = +5.08 pt, which
  clears the pre-registered +3 pt threshold for "signal": the budget
  doubling moves the plateau further at seed 0. This is a single-seed
  pilot — the binomial SE at `eval_n=512` is ≈2.2 pt near p≈0.5 — so
  the Δ is a signal, not a confirmed effect; a five-seed replication
  at 4,800 steps is the queued follow-up.
- **Second doubling (five seeds, 4,800 steps).** The queued replication
  ran seeds 1, 2, 3, 4 under the identical pre-registered protocol
  (one run per seed, no re-rolls; raw CSV/JSON in
  `results/length_sweep_attn2L_t16_4800_nope_curric4816_seed*.*`):

| Seed | Final loss | p=4 | p=8 | p=12 | p=16 | p=24 | p=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.5750 | 97.27% | 85.55% | 69.73% | 57.03% | 42.97% | 33.98% |
| 1 | 1.2211 | 95.51% | 86.72% | 75.59% | 61.13% | 46.48% | 34.96% |
| 2 | 1.7687 | 95.12% | 78.52% | 66.02% | 54.10% | 41.41% | 30.66% |
| 3 | 1.4968 | 94.53% | 78.91% | 67.19% | 49.41% | 43.95% | 31.25% |
| 4 | 1.1020 | 93.55% | 83.20% | 66.80% | 55.27% | 41.60% | 34.38% |
| **Mean ± SE (n=5)** | **1.4327 ± 0.1207** | **95.20% ± 0.61** | **82.58% ± 1.68** | **69.06% ± 1.75** | **55.39% ± 1.91** | **43.28% ± 0.93** | **33.05% ± 0.87** |

  **Verdict: the second doubling also moves the plateau across
  seeds.** The five-seed `p=16` mean at 4,800 steps is 55.39% ± 1.91
  SE, i.e. +6.80 pt over the 2,400-step five-seed mean (48.59% ± 1.14
  SE), and the approximate 95% interval for the 4,800-step mean
  (51.64–59.14%) does not overlap the 2,400-step interval
  (46.35–50.84%): under the pre-registered criteria the budget effect
  is confirmed at multi-seed level, not just in the seed-0 pilot. The
  arm remains far from solved, so the added budget continues to deepen
  the partial escape rather than break the barrier.
- **Third doubling (seed-0 pilot, 9,600 steps).** Doubling the budget
  once more to 9,600 steps with equal spans (3200/3200/3200), run once
  for seed 0 under the same pre-registered protocol (no re-rolls; raw
  CSV/JSON in `results/length_sweep_attn2L_t16_9600_nope_curric4816_seed0.*`),
  gave final loss 1.2726 and `p=16` 56.64% (p=4 96.48%, p=8 84.18%,
  p=12 71.88%, p=24 43.36%, p=32 34.96%). Against the paired 4,800-step
  seed-0 value of 57.03% (identical eval seeds), Δ = −0.39 pt, which
  falls inside the pre-registered |Δ| ≤ 2 pt band for "no signal": at
  seed 0 the budget axis is saturated — a third doubling does not move
  `p=16` beyond the 4,800-step level. This is a single-seed pilot —
  the binomial SE at `eval_n=512` is ≈2.2 pt near p≈0.5 — so the Δ is
  a saturation reading at seed-0 precision, not a confirmed null; per
  the pre-registered rule, no multi-seed replication at 9,600 steps
  is queued.
- **Evaluation-precision extension (seed-0 pilot, `eval_n=4096`).**
  Under `PREREG-4800-EVAL-EXTENSION.md` (registered at `559aea4`
  before any run), the 4,800-step seed-0 run was re-measured once —
  training identical in every respect, only `--eval-n 512 → 4096`
  changed, no re-rolls (raw CSV/JSON in
  `results/length_sweep_attn2L_t16_4800_nope_curric4816_seed0_eval4096.*`).
  Final loss 1.5750, identical to the published seed-0 run, and the
  full row is p=4 97.27%, p=8 85.18%, p=12 71.41%, p=16 60.13%,
  p=24 43.41%, p=32 32.86%. Against the published seed-0
  `eval_n=512` row, the primary endpoints move by Δ = +0.44 pt
  (p=24, pre-registered consistency band |Δ| ≤ 4.6 pt) and
  Δ = −1.12 pt (p=32, band |Δ| ≤ 4.4 pt); the p=16 consistency
  check moves by Δ = +3.10 pt (flag threshold 4.6 pt). **Verdict:
  Consistent** — both endpoints and the consistency check are
  inside their pre-registered bands, so the published tail values
  stand as measured and these 4096-eval values (binomial SE ≈
  0.77 pt at p=24, ≈ 0.73 pt at p=32) become the higher-precision
  seed-0 tail estimates, reported alongside — not replacing — the
  512-eval values. Descriptive decay at 4096 precision:
  p=16 → p=24 is 16.72 pt and p=24 → p=32 is 10.55 pt. Per the
  registered follow-up rule, exactly one follow-up (seeds 1–4 under
  this identical protocol) was queued and has since been executed
  (next bullet).
- **Evaluation-precision extension (five seeds, `eval_n=4096`).**
  The §5 follow-up ran seeds 1, 2, 3, 4 exactly once each under the
  identical protocol (no re-runs, no re-rolls; raw CSV/JSON in
  `results/length_sweep_attn2L_t16_4800_nope_curric4816_seed*_eval4096.*`,
  summary in `results/EVAL4096-5SEED-SUMMARY.md`). The five-seed
  `eval_n=4096` means are `p=24` **41.62%** (across-seed SE 1.42 pt,
  binomial SE of the mean 0.34 pt) and `p=32` **32.42%** (across-seed
  SE 0.77 pt, binomial SE of the mean 0.33 pt). Per §4–§5 these are
  reported **alongside — not replacing —** the published `eval_n=512`
  five-seed means above (`p=24` 43.28% ± 0.93 SE, `p=32` 33.05% ±
  0.87 SE); with the binomial contribution reduced to ≈0.34 pt, the
  reported SE is dominated by genuine across-seed variance (94% of
  observed variance at `p=24`, 82% at `p=32`). Every seed's final
  loss is identical to its published `eval_n=512` run, confirming
  only the evaluation size changed.

---

## ⚠️ Limitations

- **Reference implementation.** Both `gated_delta_recurrent` and
  `gated_delta_chunkwise` are plain PyTorch references: fine for study,
  verification, and CPU prototyping, not fused kernels.
- **No fused kernels**; short depthwise convolutions on q/k/v are available as
  an option (`conv_kernel_size > 0`) but are off by default, so all headline
  numbers above are without them. Scalar (not per-channel) decay; for
  per-channel gating see Kimi Linear's KDA.
- **Mostly one seed, one small configuration.** Most experiments use a
  single seed and one small configuration. The multi-seed exceptions are
  the kernel-width sweep and the round-3 conv4 follow-ups (three seeds,
  with the conv4 1L/2L arms extended to five), the conv4 NoPE follow-up
  (three seeds), the `NoPE` curriculum 8→16 follow-up (five seeds,
  0, 1, 2, 3, 4), the multi-stage curriculum follow-up (five seeds,
  0, 1, 2, 3, 4), the `abs` curriculum 8→16 follow-up (five seeds,
  0, 1, 2, 3, 4), the `RoPE` curriculum 8→16 follow-up (five
  seeds, 0, 1, 2, 3, 4), the `RoPE` curriculum 4→16 follow-up
  (five seeds, 0, 1, 2, 3, 4), the `NoPE` constant-LR baseline
  follow-up (five seeds, 0, 1, 2, 3, 4), the `RoPE`
  constant-LR baseline follow-up (five seeds, 0, 1, 2, 3, 4), and
  the `abs` constant-LR baseline follow-up (five seeds, 0, 1, 2, 3,
  4), and the 2,400-step and 4,800-step multi-stage
  budget follow-ups (five seeds, 0, 1, 2, 3, 4). The 9,600-step budget
  follow-up is a seed-0 pilot only. Treat the numbers as a reproducible smoke comparison, not a
  benchmark verdict.
- **Budget axis saturated at seed 0.** A third budget doubling (9,600
  steps, seed-0 pilot) gave `p=16` 56.64% vs the paired 4,800-step
  seed-0 value of 57.03% (Δ −0.39 pt), inside the pre-registered
  |Δ| ≤ 2 pt no-signal band: more steps alone should not be expected to
  move the `NoPE` 4→8→16 plateau beyond the 4,800-step level. This is a
  saturation reading at seed-0 precision, not a confirmed null, and per
  the pre-registered rule no multi-seed replication at 9,600 steps is
  queued.
- Exact bitwise reproducibility across PyTorch versions/hardware is not
  guaranteed, though runs are seeded and deterministic on a given setup.

---

## 📚 References

- Songlin Yang, Jan Kautz, Ali Hatamizadeh, et al. **Gated Delta Networks:
  Improving Mamba2 with Delta Rule.** arXiv:2412.06464 (2024).
  https://arxiv.org/abs/2412.06464
- Songlin Yang, Bailin Wang, Yikang Shen, et al. **Parallelizing Linear
  Transformers with the Delta Rule over Sequence Length.** arXiv:2406.06484
  (2024): the DeltaNet predecessor.
- **Qwen3-Next**: hybrid architecture using Gated DeltaNet layers for most
  of its depth. https://qwen.ai/blog?id=qwen3-next *(Qwen team blog)*
- **Kimi Linear**: Kimi Delta Attention (KDA), a per-channel-gated extension
  of GDN. arXiv:2510.26692 (2025). https://arxiv.org/abs/2510.26692

## 📄 License

MIT. See [LICENSE](LICENSE).
