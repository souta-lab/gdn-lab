"""Benchmark gated_delta_recurrent vs gated_delta_chunkwise (WY) on CPU."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from gdn_lab.gdn import gated_delta_chunkwise, gated_delta_recurrent


def parse_int_list(raw: str) -> list[int]:
    values = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"Expected positive comma-separated integers, got: {raw!r}")
    return values


def make_inputs(
    batch: int, heads: int, seq_len: int, head_dim: int, seed: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(batch, heads, seq_len, head_dim, generator=gen, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(batch, heads, seq_len, head_dim, generator=gen, dtype=dtype), dim=-1)
    v = torch.randn(batch, heads, seq_len, head_dim, generator=gen, dtype=dtype)
    alpha = torch.randn(batch, heads, seq_len, generator=gen, dtype=dtype).sigmoid()
    beta = torch.randn(batch, heads, seq_len, generator=gen, dtype=dtype).sigmoid()
    return q, k, v, alpha, beta


def bench_fn(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times_ms)


def run_benchmark(
    batch: int,
    heads: int,
    head_dim: int,
    seq_lens: list[int],
    chunk_sizes: list[int],
    warmup: int,
    iters: int,
    seed: int,
) -> list[dict]:
    rows = []
    for seq_len in seq_lens:
        q, k, v, alpha, beta = make_inputs(batch, heads, seq_len, head_dim, seed, torch.float32)

        with torch.no_grad():
            ref_out, ref_state = gated_delta_recurrent(q, k, v, alpha, beta)
            rec_fwd_ms = bench_fn(
                lambda: gated_delta_recurrent(q, k, v, alpha, beta), warmup, iters
            )

        def rec_fwdbwd() -> None:
            args = [x.detach().clone().requires_grad_(True) for x in (q, k, v, alpha, beta)]
            out, st = gated_delta_recurrent(*args)
            (out.square().mean() + st.square().mean()).backward()

        rec_fb_ms = bench_fn(rec_fwdbwd, warmup, iters)

        for chunk_size in chunk_sizes:
            with torch.no_grad():
                chk_out, chk_state = gated_delta_chunkwise(
                    q, k, v, alpha, beta, chunk_size=chunk_size
                )
                max_out_diff = (chk_out - ref_out).abs().max().item()
                max_state_diff = (chk_state - ref_state).abs().max().item()
                chk_fwd_ms = bench_fn(
                    lambda cs=chunk_size: gated_delta_chunkwise(
                        q, k, v, alpha, beta, chunk_size=cs
                    ),
                    warmup,
                    iters,
                )

            def chk_fwdbwd(cs: int = chunk_size) -> None:
                args = [x.detach().clone().requires_grad_(True) for x in (q, k, v, alpha, beta)]
                out, st = gated_delta_chunkwise(*args, chunk_size=cs)
                (out.square().mean() + st.square().mean()).backward()

            chk_fb_ms = bench_fn(chk_fwdbwd, warmup, iters)

            rows.append(
                {
                    "seq_len": seq_len,
                    "chunk_size": chunk_size,
                    "rec_fwd_ms": round(rec_fwd_ms, 3),
                    "chk_fwd_ms": round(chk_fwd_ms, 3),
                    "fwd_speedup": round(rec_fwd_ms / chk_fwd_ms, 2),
                    "rec_fb_ms": round(rec_fb_ms, 3),
                    "chk_fb_ms": round(chk_fb_ms, 3),
                    "fb_speedup": round(rec_fb_ms / chk_fb_ms, 2),
                    "max_out_diff_fp32": max_out_diff,
                    "max_state_diff_fp32": max_state_diff,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--seq-lens", type=str, default="64,128,256,512")
    parser.add_argument("--chunk-sizes", type=str, default="16,32,64")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    seq_lens = parse_int_list(args.seq_lens)
    chunk_sizes = parse_int_list(args.chunk_sizes)

    rows = run_benchmark(
        batch=args.batch,
        heads=args.heads,
        head_dim=args.head_dim,
        seq_lens=seq_lens,
        chunk_sizes=chunk_sizes,
        warmup=args.warmup,
        iters=args.iters,
        seed=args.seed,
    )

    print(
        f"Config: B={args.batch}, H={args.heads}, D={args.head_dim}, "
        f"dtype=float32, threads={args.threads}, torch={torch.__version__}"
    )
    print()
    print(
        "| T | C | Rec fwd (ms) | Chk fwd (ms) | Fwd speedup | "
        "Rec fwd+bwd (ms) | Chk fwd+bwd (ms) | Fwd+bwd speedup | Max fp32 diff |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        max_diff = max(r["max_out_diff_fp32"], r["max_state_diff_fp32"])
        print(
            f"| {r['seq_len']} | {r['chunk_size']} | "
            f"{r['rec_fwd_ms']:.2f} | {r['chk_fwd_ms']:.2f} | {r['fwd_speedup']:.2f}x | "
            f"{r['rec_fb_ms']:.2f} | {r['chk_fb_ms']:.2f} | {r['fb_speedup']:.2f}x | "
            f"{max_diff:.2e} |"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "batch": args.batch,
                "heads": args.heads,
                "head_dim": args.head_dim,
                "seq_lens": seq_lens,
                "chunk_sizes": chunk_sizes,
                "warmup": args.warmup,
                "iters": args.iters,
                "threads": args.threads,
                "seed": args.seed,
                "torch_version": torch.__version__,
            },
            "rows": rows,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
