"""Round 3: sequence-length generalization on MQAR-lite.

Pre-registered design (fixed before any run, no re-rolls):
  - Train: n_pairs=8 (sequence length 17), seed 0, batch 64, AdamW lr 3e-3,
    constant schedule, 1200 steps, d_model 64, heads 4, 1 CPU thread.
  - Models: GDN and causal attention, each at 1 layer and 2 layers
    (4 runs total, identical training streams per run via seed 0).
  - The learned positional table is sized for the longest eval length
    (max_pairs=24 -> 49 positions), while training only ever presents the
    first 17 positions; positions >= 17 stay at their random init at train
    time. That is part of the generalization question and is reported as such.
  - Eval: n_pairs in {8, 12, 16, 24}, 512 fresh examples per length,
    generator seed = 1000 + n_pairs (fixed, distinct from the round-1/2
    held-out seed 1). Accuracy only; chance = 1/32 = 3.125%.
  - One run of the full grid; results are reported whatever they are.

Usage:
    .venv/bin/python scripts/round3.py
    .venv/bin/python scripts/round3.py --runs attn-2L --json-out results/attn-2L.json
    .venv/bin/python scripts/round3.py --no-pos-emb --runs gdn-conv4-1L \
        --json-out results/round3_conv4_nope.json
"""
import argparse
from functools import partial
import json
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
STEPS = 1200
LR = 3e-3
BATCH = 64
D_MODEL = 64
HEADS = 4
TRAIN_PAIRS = 8
MAX_PAIRS = 24
EVAL_PAIRS = [8, 12, 16, 24]
EVAL_N = 512

RUNS: dict[str, tuple[Callable[..., nn.Module], int]] = {
    "gdn-1L": (GatedDeltaNetBlock, 1),
    "attn-1L": (CausalAttentionBlock, 1),
    "gdn-2L": (GatedDeltaNetBlock, 2),
    "attn-2L": (CausalAttentionBlock, 2),
    # conv4 follow-up (q-hobby-repos-0251): same protocol, GDN blocks with
    # short depthwise convs (kernel 4) on q/k/v. conv_kernel_size is recorded
    # per run so these rows stay distinguishable from the plain GDN rows.
    "gdn-conv4-1L": (partial(GatedDeltaNetBlock, conv_kernel_size=4), 1),
    "gdn-conv4-2L": (partial(GatedDeltaNetBlock, conv_kernel_size=4), 2),
}

CONV_KERNEL: dict[str, int] = {"gdn-conv4-1L": 4, "gdn-conv4-2L": 4}


class LengthModel(nn.Module):
    """RecallModel shell with a positional table sized for MAX_PAIRS."""

    def __init__(
        self,
        block: Callable[..., nn.Module],
        layers: int,
        use_pos_emb: bool = True,
    ) -> None:
        super().__init__()
        cfg = RecallConfig(n_pairs=TRAIN_PAIRS, seed=SEED)
        self.use_pos_emb = use_pos_emb
        self.embedding = nn.Embedding(cfg.n_keys + cfg.n_values, D_MODEL)
        if use_pos_emb:
            self.position: nn.Parameter | None = nn.Parameter(
                torch.randn(2 * MAX_PAIRS + 1, D_MODEL) * 0.02)
        else:
            self.register_parameter("position", None)
        self.blocks = nn.Sequential(
            *(block(D_MODEL, HEADS) for _ in range(layers)))
        self.norm = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, cfg.n_values)

    def forward(self, tokens: Tensor) -> Tensor:
        x = self.embedding(tokens)
        if self.position is not None:
            x = x + self.position[:tokens.shape[1]]
        return self.head(self.norm(self.blocks(x))[:, -1])


def evaluate(model: nn.Module, n_pairs: int) -> float:
    cfg = RecallConfig(n_pairs=n_pairs, seed=SEED)
    tokens, target = make_batch(
        EVAL_N, cfg, torch.Generator().manual_seed(1000 + n_pairs))
    model.eval()
    with torch.no_grad():
        return (model(tokens).argmax(-1) == target).float().mean().item()


def run_one(name: str, block: Callable[..., nn.Module], layers: int,
            use_pos_emb: bool = True) -> dict:
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    model = LengthModel(block, layers, use_pos_emb=use_pos_emb)
    params = sum(p.numel() for p in model.parameters())
    cfg = RecallConfig(n_pairs=TRAIN_PAIRS, seed=SEED)
    generator = torch.Generator().manual_seed(cfg.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    start = time.perf_counter()
    loss_value = float("nan")
    for _ in range(STEPS):
        model.train()
        tokens, target = make_batch(BATCH, cfg, generator)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(tokens), target)
        loss.backward()
        optimizer.step()
        loss_value = loss.item()
    elapsed = time.perf_counter() - start
    accs = {str(p): evaluate(model, p) for p in EVAL_PAIRS}
    result = dict(
        name=name,
        block="attn" if block is CausalAttentionBlock else "gdn",
        pos_emb="abs" if use_pos_emb else "none",
        conv_kernel_size=CONV_KERNEL.get(name, 0),
        params=params,
        layers=layers,
        steps=STEPS,
        loss=loss_value,
        seconds=elapsed,
        accs=accs,
    )
    acc_str = " ".join(f"p{p}={accs[str(p)]:.2%}" for p in EVAL_PAIRS)
    print(f"RESULT {name}: pos_emb={result['pos_emb']} params={params:,} "
          f"L={layers} steps={STEPS} "
          f"loss={loss_value:.4f} {acc_str} ({elapsed:.0f}s)", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        default="all",
        help="comma-separated run names (gdn-1L,attn-1L,gdn-2L,attn-2L,gdn-conv4-1L,gdn-conv4-2L) or 'all'",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="optional path to write structured JSON results",
    )
    parser.add_argument(
        "--no-pos-emb",
        action="store_true",
        help="disable learned absolute positional embeddings (NoPE control, "
             "same option as scripts/length_sweep.py)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="training/init seed (default 0, the pre-registered round-3 seed; "
             "eval generator seeds stay fixed at 1000 + n_pairs)",
    )
    args = parser.parse_args()
    global SEED
    SEED = args.seed
    torch.set_num_threads(1)
    names = list(RUNS) if args.runs == "all" else [n.strip() for n in args.runs.split(",")]
    unknown = [n for n in names if n not in RUNS]
    if unknown:
        parser.error(f"unknown run(s): {', '.join(unknown)}")

    use_pos_emb = not args.no_pos_emb
    print(f"round3: pos_emb={'abs' if use_pos_emb else 'none'} "
          f"train_pairs={TRAIN_PAIRS} eval_pairs={EVAL_PAIRS} "
          f"eval_n={EVAL_N} seed={SEED} steps={STEPS} lr={LR} "
          f"d={D_MODEL} h={HEADS} max_pairs={MAX_PAIRS}", flush=True)
    results = []
    for name in names:
        block, layers = RUNS[name]
        results.append(run_one(name, block, layers, use_pos_emb=use_pos_emb))

    if args.json_out is not None:
        payload = {
            "config": {
                "pos_emb": "abs" if use_pos_emb else "none",
                "use_pos_emb": use_pos_emb,
                "train_pairs": TRAIN_PAIRS,
                "eval_pairs": EVAL_PAIRS,
                "eval_n": EVAL_N,
                "eval_seed_formula": "1000 + n_pairs",
                "seed": SEED,
                "steps": STEPS,
                "batch_size": BATCH,
                "lr": LR,
                "schedule": "constant",
                "d_model": D_MODEL,
                "heads": HEADS,
                "max_pairs": MAX_PAIRS,
                "num_threads": 1,
                "torch_version": torch.__version__,
            },
            "runs": results,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
