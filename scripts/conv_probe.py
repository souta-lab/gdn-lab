"""MQAR-lite comparison probe: GDN with vs without short depthwise convs.

Trains two 1-layer GDN models on identical seeded recall streams: the plain
block (conv_kernel_size=0) and the paper-style variant with short depthwise
causal convolutions on q/k/v (default kernel width 4). Same protocol as
scripts/train_recall.py: AdamW lr 3e-3, batch 64, held-out batch of 512
examples drawn with seed+1.
"""
import argparse
from functools import partial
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [("steps", 400), ("batch-size", 64), ("d-model", 64),
                          ("heads", 4), ("n-pairs", 8), ("seed", 0),
                          ("conv-kernel-size", 4)]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.d_model, args.heads,
           args.conv_kernel_size) < 1:
        parser.error("steps, batch-size, d-model, heads and conv-kernel-size must be positive")
    torch.set_num_threads(1)  # Small CPU operations otherwise suffer thread overhead.
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    cfg = RecallConfig(n_pairs=args.n_pairs, seed=args.seed)
    held_tokens, held_target = make_batch(
        512, cfg, torch.Generator().manual_seed(cfg.seed + 1))
    variants = [
        ("GDN (no conv)", partial(GatedDeltaNetBlock, conv_kernel_size=0)),
        (f"GDN (conv{args.conv_kernel_size})",
         partial(GatedDeltaNetBlock, conv_kernel_size=args.conv_kernel_size)),
    ]
    results = []
    for name, block in variants:
        model = RecallModel(block, args.d_model, args.heads, 1, cfg)
        count = sum(p.numel() for p in model.parameters())
        generator = torch.Generator().manual_seed(cfg.seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        start = time.perf_counter()
        for step in range(1, args.steps + 1):
            model.train()
            tokens, target = make_batch(args.batch_size, cfg, generator)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(tokens), target)
            loss.backward()
            optimizer.step()
        elapsed = time.perf_counter() - start
        model.eval()
        with torch.no_grad():
            accuracy = (model(held_tokens).argmax(-1) == held_target).float().mean().item()
        print(f"{name}: {count:,} parameters, final train loss={loss.item():.4f}, "
              f"held-out={accuracy:.2%}, wall-clock={elapsed:.2f}s", flush=True)
        results.append((name, count, loss.item(), accuracy))
    print("\nmodel | params | final train loss | held-out accuracy")
    for name, count, loss_value, accuracy in results:
        print(f"{name} | {count} | {loss_value:.4f} | {accuracy:.2%}")


if __name__ == "__main__":
    main()
