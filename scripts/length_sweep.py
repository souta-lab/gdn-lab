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
    never presents stay at their random init, as in round 3.
  - Chance accuracy = 1/32 = 3.125%.
  - Runs may execute in parallel (--jobs); each worker still trains with
    exactly 1 torch thread and the same seed stream, so parallelism does
    not change any number, only wall time.

Usage:
    .venv/bin/python scripts/length_sweep.py --csv-out results/length_sweep.csv
    .venv/bin/python scripts/length_sweep.py --runs gdn-1L,attn-1L \
        --train-pairs 8 --steps 50 --csv-out /tmp/smoke.csv
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch import Tensor, nn
from gdn_lab.attention import CausalAttentionBlock
from gdn_lab.gdn import GatedDeltaNetBlock
from gdn_lab.recall import RecallConfig, make_batch

SEED = 0
STEPS = 600
LR = 3e-3
BATCH = 64
D_MODEL = 64
HEADS = 4
MAX_PAIRS = 32
TRAIN_PAIRS = [4, 8, 16]
EVAL_PAIRS = [4, 8, 12, 16, 24, 32]
EVAL_N = 512

RUNS: dict[str, tuple[type[nn.Module], int]] = {
    "gdn-1L": (GatedDeltaNetBlock, 1),
    "attn-1L": (CausalAttentionBlock, 1),
    "gdn-2L": (GatedDeltaNetBlock, 2),
    "attn-2L": (CausalAttentionBlock, 2),
}

CSV_FIELDS = [
    "model", "block", "layers", "params", "train_pairs", "train_seq_len",
    "eval_pairs", "eval_seq_len", "accuracy", "final_loss", "steps",
    "train_seconds", "seed", "eval_n", "eval_seed",
]


class SweepModel(nn.Module):
    """RecallModel shell with a positional table sized for MAX_PAIRS."""

    def __init__(self, block: type[nn.Module], layers: int, seed: int = SEED) -> None:
        super().__init__()
        cfg = RecallConfig(n_pairs=TRAIN_PAIRS[0], seed=seed)
        self.embedding = nn.Embedding(cfg.n_keys + cfg.n_values, D_MODEL)
        self.position = nn.Parameter(
            torch.randn(2 * MAX_PAIRS + 1, D_MODEL) * 0.02)
        self.blocks = nn.Sequential(
            *(block(D_MODEL, HEADS) for _ in range(layers)))
        self.norm = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, cfg.n_values)

    def forward(self, tokens: Tensor) -> Tensor:
        x = self.embedding(tokens) + self.position[:tokens.shape[1]]
        return self.head(self.norm(self.blocks(x))[:, -1])


def evaluate(model: nn.Module, n_pairs: int, eval_n: int, seed: int = SEED) -> float:
    cfg = RecallConfig(n_pairs=n_pairs, seed=seed)
    tokens, target = make_batch(
        eval_n, cfg, torch.Generator().manual_seed(1000 + n_pairs))
    model.eval()
    with torch.no_grad():
        return (model(tokens).argmax(-1) == target).float().mean().item()


def run_one(job: tuple[str, int, int, list[int], int, int]) -> list[dict]:
    """Train one (model, train_pairs) combination; return CSV rows."""
    name, train_pairs, steps, eval_pairs, eval_n, seed = job
    block, layers = RUNS[name]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = SweepModel(block, layers, seed=seed)
    params = sum(p.numel() for p in model.parameters())
    cfg = RecallConfig(n_pairs=train_pairs, seed=seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    start = time.perf_counter()
    loss_value = float("nan")
    for _ in range(steps):
        model.train()
        tokens, target = make_batch(BATCH, cfg, generator)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(tokens), target)
        loss.backward()
        optimizer.step()
        loss_value = loss.item()
    elapsed = time.perf_counter() - start
    rows = []
    for p in eval_pairs:
        rows.append({
            "model": name,
            "block": "attn" if block is CausalAttentionBlock else "gdn",
            "layers": layers,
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
    print(f"RESULT {name} train_pairs={train_pairs}: params={params:,} "
          f"loss={loss_value:.4f} {acc_str} ({elapsed:.0f}s)", flush=True)
    return rows


def parse_int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", default="all",
        help="comma-separated run names (gdn-1L,attn-1L,gdn-2L,attn-2L) or 'all'")
    parser.add_argument(
        "--train-pairs", type=parse_int_list, default=TRAIN_PAIRS,
        help="comma-separated training lengths in pairs (default 4,8,16)")
    parser.add_argument(
        "--eval-pairs", type=parse_int_list, default=EVAL_PAIRS,
        help="comma-separated eval lengths in pairs (default 4,8,12,16,24,32)")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--eval-n", type=int, default=EVAL_N)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="parallel worker processes (each run still uses 1 torch thread)")
    parser.add_argument(
        "--csv-out", type=Path, default=Path("results/length_sweep.csv"),
        help="path for the flat CSV results (default results/length_sweep.csv)")
    parser.add_argument(
        "--json-out", type=Path, default=None,
        help="optional path for a JSON sidecar with the full sweep config")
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

    jobs = [(name, tp, args.steps, args.eval_pairs, args.eval_n, args.seed)
            for tp in args.train_pairs for name in names]
    if args.jobs > 1:
        # Longest runs first so stragglers do not stretch parallel wall time.
        jobs.sort(key=lambda j: (-j[1], -RUNS[j[0]][1], j[0]))
    print(f"length_sweep: train_pairs={args.train_pairs} "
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

    if args.json_out is not None:
        payload = {
            "config": {
                "train_pairs": args.train_pairs,
                "eval_pairs": args.eval_pairs,
                "eval_n": args.eval_n,
                "eval_seed_formula": "1000 + n_pairs",
                "seed": args.seed,
                "steps": args.steps,
                "batch_size": BATCH,
                "lr": LR,
                "schedule": "constant",
                "d_model": D_MODEL,
                "heads": HEADS,
                "max_pairs": MAX_PAIRS,
                "num_threads_per_run": 1,
                "jobs": args.jobs,
                "torch_version": torch.__version__,
                "csv_out": str(args.csv_out),
            },
            "rows": rows,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote JSON sidecar to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
