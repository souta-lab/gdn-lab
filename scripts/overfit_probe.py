"""Overfit probe: can 1-layer GDN memorize a fixed batch of 256 recall examples?"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import torch
from torch import nn
from train_recall import RecallModel
from gdn_lab.gdn import GatedDeltaNetBlock
from gdn_lab.recall import RecallConfig, make_batch


def save_raw(payload: dict, out_prefix: Path) -> None:
    """Save overfit probe checkpoints as JSON + CSV."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    csv_path = out_prefix.with_suffix(".csv")
    rows = payload["checkpoints"]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote raw results to {json_path} and {csv_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-prefix", default="results/round1_overfit_probe",
        help="prefix for raw results (.json + .csv); pass '' to disable")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    cfg = RecallConfig(n_pairs=8, seed=0)
    tokens, target = make_batch(256, cfg, torch.Generator().manual_seed(123))
    model = RecallModel(GatedDeltaNetBlock, 64, 4, 1, cfg)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    checkpoints = []
    first_100pct_step = None
    start = time.perf_counter()
    for step in range(1, 301):
        opt.zero_grad(set_to_none=True)
        logits = model(tokens)
        loss = nn.functional.cross_entropy(logits, target)
        loss.backward()
        opt.step()
        if step % 60 == 0:
            acc = (logits.argmax(-1) == target).float().mean().item()
            print(f"step {step}: loss={loss.item():.4f} train-acc={acc:.2%}", flush=True)
            checkpoints.append({
                "step": step,
                "train_loss": loss.item(),
                "train_acc": acc,
            })
            if acc == 1.0 and first_100pct_step is None:
                first_100pct_step = step
    elapsed = time.perf_counter() - start
    if args.out_prefix != "":
        payload = {
            "config": {
                "model": "GDN", "params": params,
                "steps": 300, "log_every": 60, "batch_size": 256,
                "d_model": 64, "heads": 4, "layers": 1, "n_pairs": 8,
                "seed": 0, "data_seed": 123, "lr": 3e-3,
                "num_threads": 1, "torch_version": torch.__version__,
            },
            "first_100pct_step": first_100pct_step,
            "wall_clock_s": round(elapsed, 2),
            "checkpoints": checkpoints,
        }
        save_raw(payload, Path(args.out_prefix))


if __name__ == "__main__":
    main()
