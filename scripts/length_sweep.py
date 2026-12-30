"""Sequence-length sweep for the GDN vs attention associative-recall experiment.

Round 3 fixed one training length (8 pairs) and varied only the eval length.
This CLI generalizes that into a full sweep: every combination of training
length and model is trained once, then evaluated on a grid of lengths, and
the results are written as one flat CSV row per (run, eval length) so the
data can be plotted or re-analyzed without scraping logs.

Pre-registered defaults (fixed before the first sweep run, no re-rolls):
  - Train lengths: n_pairs in {4, 8, 16} (sequence lengths 9, 17, 33).
  - Eval lengths: n_pairs in {4, 8, 12, 16, 24, 32}, 512 fresh examples
    per length, generator seed = 1000 + n_pairs (same scheme as round 3).
  - Models: GDN and causal attention, each at 1 and 2 layers.
  - Training: seed 0, batch 64, AdamW lr 3e-3, constant schedule,
    600 steps, d_model 64, heads 4, 1 CPU thread per run.
  - The positional table is sized for the longest eval length
    (max_pairs=32 -> 65 positions); positions a given training length
    never presents stay at their random init, as in round 3. Pass
    --no-pos-emb to disable the positional table (NoPE control).
  - Chance accuracy = 1/32 = 3.125%.
  - Runs may execute in parallel (--jobs); each worker still trains with
    exactly 1 torch thread and the same seed stream, so parallelism does
    not change any number, only wall time.

Usage:
    .venv/bin/python scripts/length_sweep.py --csv-out results/length_sweep.csv
    .venv/bin/python scripts/length_sweep.py --no-pos-emb --jobs 4 \
        --csv-out results/length_sweep_nope.csv \
        --compare-with results/length_sweep.csv \
        --compare-out results/length_sweep_nope_vs_abs.csv
    .venv/bin/python scripts/length_sweep.py --runs gdn-1L,attn-1L \
        --train-pairs 8 --steps 50 --csv-out /tmp/smoke.csv
    .venv/bin/python scripts/length_sweep.py --pos-mode rope \
        --runs attn-1L,attn-2L --train-pairs 4 --jobs 2 \
        --csv-out results/length_sweep_rope_t4.csv \
        --compare-with results/length_sweep.csv \
        --compare-out results/length_sweep_rope_t4_vs_abs.csv --compare-subset
"""
import argparse
import csv
from functools import partial
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch import Tensor, nn
from gdn_lab.attention import CausalAttentionBlock
from gdn_lab.gdn import GatedDeltaNetBlock
from gdn_lab.recall import RecallConfig, make_batch

SEED = 0
STEPS = 600
LR = 3e-3
WARMUP_STEPS = 100
BATCH = 64
D_MODEL = 64
HEADS = 4
MAX_PAIRS = 32
TRAIN_PAIRS = [4, 8, 16]
EVAL_PAIRS = [4, 8, 12, 16, 24, 32]
EVAL_N = 512

RUNS: dict[str, tuple[Callable[..., nn.Module], int]] = {
    "gdn-1L": (GatedDeltaNetBlock, 1),
    "attn-1L": (CausalAttentionBlock, 1),
    "gdn-2L": (GatedDeltaNetBlock, 2),
    "attn-2L": (CausalAttentionBlock, 2),
    "gdn-conv4-1L": (partial(GatedDeltaNetBlock, conv_kernel_size=4), 1),
    "gdn-conv4-2L": (partial(GatedDeltaNetBlock, conv_kernel_size=4), 2),
}

CONV_KERNEL: dict[str, int] = {"gdn-conv4-1L": 4, "gdn-conv4-2L": 4}

CSV_FIELDS = [
    "model", "block", "layers", "pos_emb", "params", "train_pairs", "train_seq_len",
    "eval_pairs", "eval_seq_len", "accuracy", "final_loss", "steps",
    "train_seconds", "seed", "eval_n", "eval_seed",
]

COMPARE_CSV_FIELDS = [
    "model", "block", "layers", "train_pairs", "train_seq_len",
    "eval_pairs", "eval_seq_len", "abs_params", "nope_params",
    "abs_final_loss", "nope_final_loss", "abs_accuracy", "nope_accuracy",
    "delta_accuracy", "steps", "seed", "eval_n", "eval_seed",
]

POS_MODES = ("abs", "nope", "rope")


def compare_csv_fields(other_label: str) -> list[str]:
    """Comparison CSV fields for a baseline-vs-<other_label> join."""
    return [
        field.replace("nope", other_label) for field in COMPARE_CSV_FIELDS
    ]


class SweepModel(nn.Module):
    """RecallModel shell with a selectable position mode.

    ``abs`` adds the learned absolute positional table, ``nope`` adds no
    positional signal at all, and ``rope`` drops the table and applies
    rotary embeddings to the q/k projections of attention blocks (GDN
    blocks take no rotary; their recurrence is already position-aware
    through the state, so in rope mode they run table-free like NoPE).
    """

    def __init__(
        self,
        block: Callable[..., nn.Module],
        layers: int,
        seed: int = SEED,
        use_pos_emb: bool = True,
        pos_mode: str | None = None,
    ) -> None:
        super().__init__()
        if pos_mode is None:
            pos_mode = "abs" if use_pos_emb else "nope"
        if pos_mode not in POS_MODES:
            raise ValueError(f"unknown pos_mode: {pos_mode!r}")
        cfg = RecallConfig(n_pairs=TRAIN_PAIRS[0], seed=seed)
        self.pos_mode = pos_mode
        self.use_pos_emb = pos_mode == "abs"
        self.embedding = nn.Embedding(cfg.n_keys + cfg.n_values, D_MODEL)
        if self.use_pos_emb:
            self.position: nn.Parameter | None = nn.Parameter(
                torch.randn(2 * MAX_PAIRS + 1, D_MODEL) * 0.02)
        else:
            self.register_parameter("position", None)
        def make_block() -> nn.Module:
            if pos_mode == "rope" and block is CausalAttentionBlock:
                return block(D_MODEL, HEADS, use_rope=True)
            return block(D_MODEL, HEADS)
        self.blocks = nn.Sequential(*(make_block() for _ in range(layers)))
        self.norm = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, cfg.n_values)

    def forward(self, tokens: Tensor) -> Tensor:
        x = self.embedding(tokens)
        if self.position is not None:
            x = x + self.position[:tokens.shape[1]]
        return self.head(self.norm(self.blocks(x))[:, -1])


def evaluate(model: nn.Module, n_pairs: int, eval_n: int, seed: int = SEED) -> float:
    cfg = RecallConfig(n_pairs=n_pairs, seed=seed)
    tokens, target = make_batch(
        eval_n, cfg, torch.Generator().manual_seed(1000 + n_pairs))
    model.eval()
    with torch.no_grad():
        return (model(tokens).argmax(-1) == target).float().mean().item()


def run_one(job: tuple) -> list[dict]:
    """Train one (model, train_pairs) combination; return CSV rows."""
    curriculum_stages = None
    curriculum_stage_spans = None
    if len(job) == 6:
        name, train_pairs, steps, eval_pairs, eval_n, seed = job
        pos_mode = "abs"
        lr_schedule, warmup_steps, curriculum_from = "constant", WARMUP_STEPS, None
    elif len(job) == 7 and isinstance(job[6], bool):
        name, train_pairs, steps, eval_pairs, eval_n, seed, use_pos_emb = job
        pos_mode = "abs" if use_pos_emb else "nope"
        lr_schedule, warmup_steps, curriculum_from = "constant", WARMUP_STEPS, None
    elif len(job) == 7:
        name, train_pairs, steps, eval_pairs, eval_n, seed, pos_mode = job
        lr_schedule, warmup_steps, curriculum_from = "constant", WARMUP_STEPS, None
    elif len(job) == 11:
        (name, train_pairs, steps, eval_pairs, eval_n, seed, pos_mode,
         lr_schedule, warmup_steps, curriculum_from,
         curriculum_stages) = job
        curriculum_stage_spans = None
    elif len(job) == 12:
        (name, train_pairs, steps, eval_pairs, eval_n, seed, pos_mode,
         lr_schedule, warmup_steps, curriculum_from,
         curriculum_stages, curriculum_stage_spans) = job
    else:
        (name, train_pairs, steps, eval_pairs, eval_n, seed, pos_mode,
         lr_schedule, warmup_steps, curriculum_from) = job
    block, layers = RUNS[name]
    pos_emb = {"abs": "abs", "nope": "none", "rope": "rope"}[pos_mode]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = SweepModel(block, layers, seed=seed, pos_mode=pos_mode)
    params = sum(p.numel() for p in model.parameters())
    cfg = RecallConfig(n_pairs=train_pairs, seed=seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = None
    if lr_schedule == "warmup-cosine":
        import math

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(1, steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    elif lr_schedule != "constant":
        raise ValueError(f"unknown lr_schedule: {lr_schedule!r}")
    # Length curriculum: the first half of the step budget trains at
    # ``curriculum_from`` pairs, the second half at ``train_pairs``. The
    # data generator is a single stream seeded with cfg.seed throughout;
    # only n_pairs changes at the switch step.
    switch_step = steps // 2 if curriculum_from is not None else None
    # Multi-stage curriculum (``curriculum_stages``, e.g. (4, 8, 16)): the
    # step budget is split into equal spans, one per stage, in order. The
    # final stage must be ``train_pairs``. Mutually exclusive with the
    # single-switch ``curriculum_from`` form.
    stage_spans: list[tuple[int, int, int]] = []
    if curriculum_stages is not None:
        if curriculum_from is not None:
            raise ValueError("curriculum_stages conflicts with curriculum_from")
        stages = [int(x) for x in curriculum_stages]
        if len(stages) < 2 or any(b <= a for a, b in zip(stages, stages[1:])):
            raise ValueError(f"curriculum_stages must be strictly increasing: {stages}")
        if stages[-1] != train_pairs:
            raise ValueError(
                f"final curriculum stage {stages[-1]} != train_pairs {train_pairs}")
        n_stages = len(stages)
        if curriculum_stage_spans is not None:
            spans = [int(x) for x in curriculum_stage_spans]
            if len(spans) != n_stages or any(x <= 0 for x in spans):
                raise ValueError(
                    f"curriculum_stage_spans must be {n_stages} positive ints: {spans}")
            if sum(spans) != steps:
                raise ValueError(
                    f"curriculum_stage_spans sum {sum(spans)} != steps {steps}")
            bounds = [0]
            for x in spans:
                bounds.append(bounds[-1] + x)
            stage_spans = [
                (stages[i], bounds[i], bounds[i + 1]) for i in range(n_stages)]
        else:
            stage_spans = [
                (stages[i], steps * i // n_stages, steps * (i + 1) // n_stages)
                for i in range(n_stages)]

    def pairs_at(step: int) -> int:
        for pairs, lo, hi in stage_spans:
            if lo <= step < hi:
                return pairs
        return train_pairs

    if stage_spans:
        cfg = RecallConfig(n_pairs=stage_spans[0][0], seed=seed)
    start = time.perf_counter()
    loss_value = float("nan")
    current_pairs = stage_spans[0][0] if stage_spans else train_pairs
    for step in range(steps):
        if stage_spans:
            wanted = pairs_at(step)
            if wanted != current_pairs:
                cfg = RecallConfig(n_pairs=wanted, seed=seed)
                current_pairs = wanted
        elif switch_step is not None and step == switch_step:
            cfg = RecallConfig(n_pairs=train_pairs, seed=seed)
        elif switch_step is not None and step < switch_step:
            cfg = RecallConfig(n_pairs=curriculum_from, seed=seed)
        model.train()
        tokens, target = make_batch(BATCH, cfg, generator)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(tokens), target)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        loss_value = loss.item()
    elapsed = time.perf_counter() - start
    rows = []
    for p in eval_pairs:
        rows.append({
            "model": name,
            "block": "attn" if block is CausalAttentionBlock else "gdn",
            "layers": layers,
            "pos_emb": pos_emb,
            "params": params,
            "train_pairs": train_pairs,
            "train_seq_len": 2 * train_pairs + 1,
            "eval_pairs": p,
            "eval_seq_len": 2 * p + 1,
            "accuracy": round(evaluate(model, p, eval_n, seed=seed), 6),
            "final_loss": round(loss_value, 6),
            "steps": steps,
            "train_seconds": round(elapsed, 3),
            "seed": seed,
            "eval_n": eval_n,
            "eval_seed": 1000 + p,
        })
    acc_str = " ".join(
        f"p{r['eval_pairs']}={r['accuracy']:.2%}" for r in rows)
    print(f"RESULT {name} pos_emb={pos_emb} train_pairs={train_pairs} "
          f"lr_schedule={lr_schedule} curriculum_from={curriculum_from} "
          f"curriculum_stages={curriculum_stages} curriculum_stage_spans={curriculum_stage_spans}: "
          f"params={params:,} "
          f"loss={loss_value:.4f} {acc_str} ({elapsed:.0f}s)", flush=True)
    return rows


def build_comparison_rows(
    abs_rows: list[dict],
    nope_rows: list[dict],
    other_label: str = "nope",
    subset: bool = False,
) -> list[dict]:
    """Join absolute-position and other-mode sweep rows on run/eval keys.

    With ``subset=True`` the baseline may cover a wider grid; only keys
    present in the other-mode rows are compared (used for the small
    train_pairs=4 RoPE sweep against the full-grid baseline CSVs).
    """
    def key_of(row: dict) -> tuple:
        return (
            row["model"],
            row["block"],
            int(row["layers"]),
            int(row["train_pairs"]),
            int(row["train_seq_len"]),
            int(row["eval_pairs"]),
            int(row["eval_seq_len"]),
            int(row["steps"]),
            int(row["seed"]),
            int(row["eval_n"]),
            int(row["eval_seed"]),
        )

    abs_by_key = {key_of(r): r for r in abs_rows}
    nope_by_key = {key_of(r): r for r in nope_rows}
    if subset:
        abs_by_key = {k: v for k, v in abs_by_key.items() if k in nope_by_key}
    if set(abs_by_key) != set(nope_by_key):
        missing_abs = sorted(set(nope_by_key) - set(abs_by_key))
        missing_nope = sorted(set(abs_by_key) - set(nope_by_key))
        raise ValueError(
            f"comparison grid mismatch: missing_in_abs={len(missing_abs)} "
            f"missing_in_nope={len(missing_nope)}"
        )

    compared = []
    for key in sorted(abs_by_key, key=lambda k: (k[3], k[0], k[5])):
        a = abs_by_key[key]
        n = nope_by_key[key]
        abs_acc = float(a["accuracy"])
        nope_acc = float(n["accuracy"])
        compared.append({
            "model": key[0],
            "block": key[1],
            "layers": key[2],
            "train_pairs": key[3],
            "train_seq_len": key[4],
            "eval_pairs": key[5],
            "eval_seq_len": key[6],
            "abs_params": int(a["params"]),
            f"{other_label}_params": int(n["params"]),
            "abs_final_loss": round(float(a["final_loss"]), 6),
            f"{other_label}_final_loss": round(float(n["final_loss"]), 6),
            "abs_accuracy": round(abs_acc, 6),
            f"{other_label}_accuracy": round(nope_acc, 6),
            "delta_accuracy": round(nope_acc - abs_acc, 6),
            "steps": key[7],
            "seed": key[8],
            "eval_n": key[9],
            "eval_seed": key[10],
        })
    return compared


def parse_int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _stage_span_rows(stages, steps, spans):
    if spans:
        bounds = [0]
        for x in spans:
            bounds.append(bounds[-1] + x)
        return [[p, bounds[i], bounds[i + 1]] for i, p in enumerate(stages)]
    n = len(stages)
    return [[p, steps * i // n, steps * (i + 1) // n] for i, p in enumerate(stages)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", default="all",
        help="comma-separated run names (gdn-1L,attn-1L,gdn-2L,attn-2L,gdn-conv4-1L,gdn-conv4-2L) or 'all'")
    parser.add_argument(
        "--train-pairs", type=parse_int_list, default=TRAIN_PAIRS,
        help="comma-separated training lengths in pairs (default 4,8,16)")
    parser.add_argument(
        "--eval-pairs", type=parse_int_list, default=EVAL_PAIRS,
        help="comma-separated eval lengths in pairs (default 4,8,12,16,24,32)")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument(
        "--lr-schedule", choices=("constant", "warmup-cosine"),
        default="constant",
        help="LR schedule: constant (default) or linear warmup "
             "(--warmup-steps) followed by cosine decay to 0")
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument(
        "--curriculum-from", type=int, default=None,
        help="length curriculum: train the first half of the steps at this "
             "many pairs, then switch to --train-pairs for the second half")
    parser.add_argument(
        "--curriculum-stages", type=parse_int_list, default=None,
        help="multi-stage length curriculum: comma-separated stage lengths "
             "in pairs (e.g. 4,8,16); the step budget is split into equal "
             "spans, one per stage, and the final stage must equal each "
             "--train-pairs value. Conflicts with --curriculum-from")
    parser.add_argument(
        "--curriculum-stage-spans", type=parse_int_list, default=None,
        help="per-stage step spans for --curriculum-stages (e.g. 200,400,600); "
             "must have one positive entry per stage and sum to --steps. "
             "Default: equal spans. Requires --curriculum-stages")
    parser.add_argument("--eval-n", type=int, default=EVAL_N)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--no-pos-emb", action="store_true",
        help="disable learned absolute positional embeddings (NoPE control; "
             "legacy alias for --pos-mode nope)")
    parser.add_argument(
        "--pos-mode", choices=POS_MODES, default=None,
        help="position mode: abs (learned table, default), nope (none), or "
             "rope (rotary q/k in attention blocks, no table)")
    parser.add_argument(
        "--compare-subset", action="store_true",
        help="compare only the baseline rows whose keys appear in this run "
             "(baseline CSV may cover a wider grid)")
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="parallel worker processes (each run still uses 1 torch thread)")
    parser.add_argument(
        "--csv-out", type=Path, default=Path("results/length_sweep.csv"),
        help="path for the flat CSV results (default results/length_sweep.csv)")
    parser.add_argument(
        "--json-out", type=Path, default=None,
        help="optional path for a JSON sidecar with the full sweep config")
    parser.add_argument(
        "--compare-with", type=Path, default=None,
        help="optional baseline CSV (absolute pos emb) to join into a comparison CSV")
    parser.add_argument(
        "--compare-out", type=Path, default=None,
        help="output path for the side-by-side abs vs NoPE comparison CSV")
    args = parser.parse_args(argv)

    names = list(RUNS) if args.runs == "all" else [
        n.strip() for n in args.runs.split(",") if n.strip()]
    if not names:
        parser.error("--runs must select at least one run")
    unknown = [n for n in names if n not in RUNS]
    if unknown:
        parser.error(f"unknown run(s): {', '.join(unknown)}")
    if not args.train_pairs or not args.eval_pairs:
        parser.error("--train-pairs and --eval-pairs must be non-empty")
    if min(args.steps, args.eval_n, args.jobs) < 1:
        parser.error("--steps, --eval-n, and --jobs must be positive")
    for p in args.train_pairs + args.eval_pairs:
        if not 1 <= p <= MAX_PAIRS:
            parser.error(f"n_pairs must be within 1..{MAX_PAIRS}, got {p}")
    if (args.compare_with is None) != (args.compare_out is None):
        parser.error("--compare-with and --compare-out must be provided together")
    if args.pos_mode is not None and args.no_pos_emb and args.pos_mode != "nope":
        parser.error("--no-pos-emb conflicts with --pos-mode " + args.pos_mode)
    pos_mode = args.pos_mode or ("nope" if args.no_pos_emb else "abs")
    if args.compare_with is not None and pos_mode == "abs":
        parser.error("--compare-with requires a non-abs --pos-mode")

    if args.curriculum_stages is not None:
        if args.curriculum_from is not None:
            parser.error("--curriculum-stages conflicts with --curriculum-from")
        stages = args.curriculum_stages
        if len(stages) < 2 or any(
                b <= a for a, b in zip(stages, stages[1:])):
            parser.error("--curriculum-stages must be strictly increasing")
        for p in stages:
            if not 1 <= p <= MAX_PAIRS:
                parser.error(f"curriculum stage must be within 1..{MAX_PAIRS}, got {p}")
        if any(tp != stages[-1] for tp in args.train_pairs):
            parser.error("--curriculum-stages final stage must equal every "
                         "--train-pairs value")
    if args.curriculum_stage_spans is not None:
        if args.curriculum_stages is None:
            parser.error("--curriculum-stage-spans requires --curriculum-stages")
        spans = args.curriculum_stage_spans
        if len(spans) != len(args.curriculum_stages) or any(x <= 0 for x in spans):
            parser.error("--curriculum-stage-spans must have one positive entry per stage")
        if sum(spans) != args.steps:
            parser.error(f"--curriculum-stage-spans sum {sum(spans)} != --steps {args.steps}")
    use_pos_emb = pos_mode == "abs"
    pos_emb = {"abs": "abs", "nope": "none", "rope": "rope"}[pos_mode]
    jobs = [(name, tp, args.steps, args.eval_pairs, args.eval_n, args.seed,
             pos_mode, args.lr_schedule, args.warmup_steps,
             args.curriculum_from,
             tuple(args.curriculum_stages) if args.curriculum_stages else None,
             tuple(args.curriculum_stage_spans) if args.curriculum_stage_spans else None)
            for tp in args.train_pairs for name in names]
    if args.jobs > 1:
        # Longest runs first so stragglers do not stretch parallel wall time.
        jobs.sort(key=lambda j: (-j[1], -RUNS[j[0]][1], j[0]))
    print(f"length_sweep: pos_emb={pos_emb} train_pairs={args.train_pairs} "
          f"eval_pairs={args.eval_pairs} eval_n={args.eval_n} seed={args.seed} "
          f"steps={args.steps} lr={LR} d={D_MODEL} h={HEADS} "
          f"max_pairs={MAX_PAIRS} jobs={args.jobs} runs={len(jobs)}",
          flush=True)

    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            per_job = list(pool.map(run_one, jobs))
    else:
        per_job = [run_one(job) for job in jobs]
    rows = [row for job_rows in per_job for row in job_rows]
    rows.sort(key=lambda r: (r["train_pairs"], r["model"], r["eval_pairs"]))

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.csv_out}", flush=True)

    if args.compare_with is not None and args.compare_out is not None:
        with args.compare_with.open(newline="") as f:
            abs_rows = list(csv.DictReader(f))
        compared = build_comparison_rows(
            abs_rows, rows, other_label=pos_mode, subset=args.compare_subset)
        args.compare_out.parent.mkdir(parents=True, exist_ok=True)
        with args.compare_out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=compare_csv_fields(pos_mode))
            writer.writeheader()
            writer.writerows(compared)
        print(f"wrote {len(compared)} comparison rows to {args.compare_out}", flush=True)

    if args.json_out is not None:
        payload = {
            "config": {
                "pos_emb": pos_emb,
                "pos_mode": pos_mode,
                "use_pos_emb": use_pos_emb,
                "train_pairs": args.train_pairs,
                "eval_pairs": args.eval_pairs,
                "eval_n": args.eval_n,
                "eval_seed_formula": "1000 + n_pairs",
                "seed": args.seed,
                "steps": args.steps,
                "batch_size": BATCH,
                "lr": LR,
                "schedule": args.lr_schedule,
                "warmup_steps": args.warmup_steps,
                "curriculum_from_pairs": args.curriculum_from,
                "curriculum_switch_step": (
                    args.steps // 2 if args.curriculum_from is not None
                    else None),
                "curriculum_stages": args.curriculum_stages,
                "curriculum_stage_spans": (
                    _stage_span_rows(args.curriculum_stages, args.steps,
                                     args.curriculum_stage_spans)
                    if args.curriculum_stages else None),
                "d_model": D_MODEL,
                "heads": HEADS,
                "max_pairs": MAX_PAIRS,
                "num_threads_per_run": 1,
                "jobs": args.jobs,
                "torch_version": torch.__version__,
                "csv_out": str(args.csv_out),
                "conv_kernel_size": {name: CONV_KERNEL.get(name, 0) for name in names},
            },
            "rows": rows,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote JSON sidecar to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
