"""Recompute the README round-1 tables from committed raw outputs.

Reads:
  - results/round1_L1_s400_seed0.json   (headline: 1 layer, 400 steps)
  - results/round1_L1_s2000_seed0.json  (follow-up: 1 layer, 2000 steps)
  - results/round1_L2_s1200_seed0.json  (follow-up: 2 layers, 1200 steps)
  - results/round1_overfit_probe.json   (follow-up: fixed 256-example overfit)

Checks every README round-1 cell: headline params, final train loss
(half-up to 4 decimals), and held-out accuracy (half-up to 2 decimals,
percent); follow-up probe held-out accuracies; and overfit probe reaching
100% train accuracy at step 60. Exits non-zero if any raw file is missing
or any cell disagrees. Half-up vs half-even differences are reported as ties.
"""
import json
import sys
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

# README round-1 expected values.
EXPECTED_HEADLINE = {
    "GDN": {"params": 62056, "loss": "2.7148", "acc": "16.60"},
    "Attention": {"params": 57376, "loss": "2.5999", "acc": "16.41"},
}
EXPECTED_PROBES = {
    "round1_L1_s2000_seed0": {"GDN": "19.14", "Attention": "19.92"},
    "round1_L2_s1200_seed0": {"GDN": "18.75", "Attention": "100.00"},
}
EXPECTED_OVERFIT_STEP = 60
EXPECTED_OVERFIT_ACC = "100.00"


def fmt(x: float, places: int, rounding) -> str:
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(x)).quantize(q, rounding=rounding))


def _load_json(stem: str) -> dict:
    path = RESULTS / f"{stem}.json"
    if not path.exists():
        raise FileNotFoundError(f"missing raw output: {path}")
    return json.loads(path.read_text())


def verify() -> tuple[int, list[str], list[str]]:
    headline = _load_json("round1_L1_s400_seed0")
    probes = {stem: _load_json(stem) for stem in EXPECTED_PROBES}
    overfit = _load_json("round1_overfit_probe")

    fails, ties, checks = [], [], 0

    def cmp(label: str, raw: float, places: int, expected: str) -> None:
        nonlocal checks
        checks += 1
        got = fmt(raw, places, ROUND_HALF_UP)
        if got != fmt(raw, places, ROUND_HALF_EVEN):
            ties.append(f"{label}: raw={raw!r} half-up={got}")
        if got != expected:
            fails.append(f"{label}: recomputed {got} != README {expected}")

    headline_by_model = {r["model"]: r for r in headline["results"]}
    for model, exp in EXPECTED_HEADLINE.items():
        row = headline_by_model[model]
        checks += 1
        if row["params"] != exp["params"]:
            fails.append(f"headline {model} params {row['params']} != README {exp['params']}")
        cmp(f"headline {model} loss", row["final_train_loss"], 4, exp["loss"])
        cmp(f"headline {model} acc", row["held_out_accuracy"] * 100, 2, exp["acc"])

    for stem, exp_models in EXPECTED_PROBES.items():
        by_model = {r["model"]: r for r in probes[stem]["results"]}
        for model, exp_acc in exp_models.items():
            cmp(f"{stem} {model} acc", by_model[model]["held_out_accuracy"] * 100, 2, exp_acc)

    checks += 1
    if overfit["first_100pct_step"] != EXPECTED_OVERFIT_STEP:
        fails.append(
            f"overfit first_100pct_step {overfit['first_100pct_step']} "
            f"!= README {EXPECTED_OVERFIT_STEP}"
        )
    ckpt_by_step = {c["step"]: c for c in overfit["checkpoints"]}
    cmp("overfit step 60 acc", ckpt_by_step[EXPECTED_OVERFIT_STEP]["train_acc"] * 100,
        2, EXPECTED_OVERFIT_ACC)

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
