"""Recompute the README round-2 tables from committed raw outputs.

Reads results/round2_<name>.json for every run in scripts/round2.py's
RUNS table (each file holds that run's raw result, as written by
scripts/round2.py) and checks every README round-2 cell: held-out
accuracy (half-up to 2 decimals, percent), final loss for the 4,000-step
cosine runs (half-up to 4 decimals), and parameter counts. Also checks
the difficulty-scaling ranges (min-max over the runs at each n_pairs).
Exits non-zero if any raw file is missing or any cell disagrees.
Half-up vs half-even differences are reported as ties.
"""
import json
import sys
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

# README round-2 expected values (origin/main README, round-2 section).
EXPECTED_ACC = {  # held-out accuracy, percent, 2 decimals
    "base-1L": "16.80", "base-2L": "18.75",
    "a95-1L": "18.36", "a99-1L": "16.41", "a999-1L": "15.82",
    "a99b90-1L": "15.23", "a95-lr1e3": "18.55", "a95-lr1e2": "18.75",
    "a99-lr1e3": "18.16", "a99-lr1e2": "16.99",
    "a95-2L": "16.41", "a99-2L": "15.82",
    "a99-h2-1L": "16.60", "a99-h1-1L": "16.99",
    "big-1L": "17.38", "big-attn": "12.70",
    "base-cos4k": "20.51", "base-2L-cos4k": "19.73", "a99-cos4k": "17.77",
    "a99-p2": "51.37",
}
EXPECTED_LOSS = {  # final train loss, 4 decimals (cosine runs only in README)
    "base-cos4k": "1.9776", "base-2L-cos4k": "1.9464", "a99-cos4k": "1.9961",
}
EXPECTED_PARAMS = {
    "base-1L": 62056, "a99-h2-1L": 61796, "a99-h1-1L": 61666,
    "big-1L": 230568, "big-attn": 213024,
}
# Difficulty scaling: README gives ranges over the 1,200-step GDN runs at each
# n_pairs (p2: a99-p2; p4: a99-p4, base-p4; p8: all 1,200-step GDN runs).
EXPECTED_RANGE = {2: ("51.37", "51.37"), 4: ("29.69", "30.47"),
                  8: ("15.23", "18.75")}


def fmt(x: float, places: int, rounding) -> str:
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(x)).quantize(q, rounding=rounding))


def verify() -> tuple[int, list[str], list[str]]:
    names = list(EXPECTED_ACC) + ["a99-p4", "base-p4"]
    runs = {}
    for name in names:
        path = RESULTS / f"round2_{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing raw output: {path}")
        runs[name] = json.loads(path.read_text())

    fails, ties, checks = [], [], 0

    def cmp(label, raw, places, expected):
        nonlocal checks
        checks += 1
        got = fmt(raw, places, ROUND_HALF_UP)
        if got != fmt(raw, places, ROUND_HALF_EVEN):
            ties.append(f"{label}: raw={raw!r} half-up={got}")
        if got != expected:
            fails.append(f"{label}: recomputed {got} != README {expected}")

    for name, exp in EXPECTED_ACC.items():
        cmp(f"{name} acc", runs[name]["acc"] * 100, 2, exp)
    for name, exp in EXPECTED_LOSS.items():
        cmp(f"{name} loss", runs[name]["loss"], 4, exp)
    for name, exp in EXPECTED_PARAMS.items():
        checks += 1
        if runs[name]["params"] != exp:
            fails.append(f"{name} params {runs[name]['params']} != README {exp}")
    for pairs, (lo, hi) in EXPECTED_RANGE.items():
        accs = [
            r["acc"] * 100 for r in runs.values()
            if r["n_pairs"] == pairs and r["steps"] == 1200 and r["gates"] != "-"
        ]
        cmp(f"p{pairs} range min", min(accs), 2, lo)
        cmp(f"p{pairs} range max", max(accs), 2, hi)

    return checks, fails, ties


def main() -> None:
    try:
        checks, fails, ties = verify()
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
    print(f"checks={checks} fails={len(fails)} ties={len(ties)}")
    for f in fails:
        print("FAIL:", f)
    for t in ties:
        print("TIE:", t)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
