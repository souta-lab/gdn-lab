"""Conv-probe table helpers: README recompute, Markdown render, and verify().

Two responsibilities live in this module:

1. Recompute the README conv multi-seed table from committed raw outputs.
   Reads results/conv_probe_k{k}_seed{s}.json for k in {2, 4, 8} and seeds
   {0, 1, 2} (each file holds that run's no-conv and conv rows, as written
   by scripts/conv_probe.py) and prints the mean +/- SE rows exactly as
   they appear in the README: SE = sample SD / sqrt(n), paired delta is
   conv_k - no_conv per seed. Exits non-zero if any raw file is missing.
   Run as ``python scripts/conv_probe_table.py``.

2. Markdown table rendering and verification for conv-probe style rows.
   `scripts/conv_probe.py` prints its comparison as a plain-text table
   whose numbers are formatted with Python's round-half-even float
   formatting.  The helpers below render the same rows as a Markdown
   table and provide `verify()` to check a rendered table against the
   source rows using **round-half-up** (the convention readers expect
   from printed tables): a value exactly on a ``.xx5`` tie rounds away
   from zero, so ``2.675`` renders as ``2.68``, not the ``2.67`` that
   banker's rounding would produce.
"""
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
import statistics
import sys

RESULTS = Path(__file__).resolve().parents[1] / "results"
KERNELS = [2, 4, 8]
SEEDS = [0, 1, 2]

HEADER = "model | params | final train loss | held-out accuracy"
SEPARATOR = "--- | ---: | ---: | ---:"


def mean_se(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def round_half_up(value: float, places: int = 2) -> Decimal:
    """Round ``value`` to ``places`` decimals, ties away from zero."""
    quantum = Decimal(1).scaleb(-places)
    return Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP)


def format_row(name: str, params: int, loss: float, accuracy: float) -> str:
    loss_s = f"{round_half_up(loss, 4):.4f}"
    acc_s = f"{round_half_up(accuracy * 100, 2):.2f}%"
    return f"{name} | {params:,} | {loss_s} | {acc_s}"


def format_table(rows) -> str:
    """Render ``(name, params, loss, accuracy)`` rows as a Markdown table."""
    lines = [HEADER, SEPARATOR]
    lines += [format_row(*row) for row in rows]
    return "\n".join(lines)


def verify(rows, table_text: str) -> list[str]:
    """Check ``table_text`` against source ``rows`` with half-up rounding.

    Returns a list of mismatch descriptions; an empty list means every data
    row in the table matches the half-up rendering of the source rows,
    including exact ``.xx5`` ties (the half-up tie check).
    """
    expected = [format_row(*row) for row in rows]
    actual = [
        line.strip()
        for line in table_text.splitlines()
        if line.strip() and not line.startswith(("model |", "--- |"))
    ]
    problems = []
    if len(actual) != len(expected):
        problems.append(f"row count: table has {len(actual)}, expected {len(expected)}")
    for i, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            problems.append(f"row {i}: table {got!r} != half-up {want!r}")
    return problems


def main() -> None:
    per_kernel: dict[int, dict[int, dict]] = {}
    no_conv: dict[int, dict] = {}
    for k in KERNELS:
        per_kernel[k] = {}
        for s in SEEDS:
            path = RESULTS / f"conv_probe_k{k}_seed{s}.json"
            if not path.exists():
                print(f"missing raw output: {path}", file=sys.stderr)
                sys.exit(1)
            rows = {r["conv_kernel_size"]: r
                    for r in json.loads(path.read_text())["results"]}
            per_kernel[k][s] = rows[k]
            stable = {key: rows[0][key] for key in
                      ("model", "conv_kernel_size", "params",
                       "final_train_loss", "held_out_accuracy")}
            if s in no_conv and no_conv[s] != stable:
                print(f"no-conv row for seed {s} differs between raw files",
                      file=sys.stderr)
                sys.exit(1)
            rows[0] = stable
            no_conv[s] = rows[0]

    def row(label: str, rows_by_seed: dict[int, dict]) -> str:
        losses = [rows_by_seed[s]["final_train_loss"] for s in SEEDS]
        accs = [rows_by_seed[s]["held_out_accuracy"] * 100 for s in SEEDS]
        lm, lse = mean_se(losses)
        am, ase = mean_se(accs)
        seeds = " | ".join(f"{a:.2f}%" for a in accs)
        return (f"| {label} | {rows_by_seed[0]['params']:,} | {seeds} | "
                f"{lm:.4f} ± {lse:.4f} | **{am:.2f}% ± {ase:.2f}** |")

    print(row("GDN (no conv)", no_conv))
    for k in KERNELS:
        deltas = [(per_kernel[k][s]["held_out_accuracy"]
                   - no_conv[s]["held_out_accuracy"]) * 100 for s in SEEDS]
        dm, dse = mean_se(deltas)
        print(row(f"GDN (conv{k})", per_kernel[k]) + f" {dm:+.2f} ± {dse:.2f} |")


if __name__ == "__main__":
    main()
