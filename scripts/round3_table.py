"""Recompute the README round-3 tables from committed raw outputs.

Reads results/round3.json, results/round3_conv4.json, and
results/round3_conv4_nope.json and checks every cell in the README
round-3 section and its five follow-up tables (main 4-model table,
conv4 seed-0 table, conv4 3-seed and 5-seed aggregates, paired-seed
1L-2L difference, and conv4 1L NoPE 3-seed aggregate + per-seed rows).
All percentages use half-up rounding to 2 decimals, final losses to 4
decimals, and SE = sample SD / sqrt(n). Half-up vs half-even differences
are reported as ties. Exits non-zero if any raw file is missing or any
cell disagrees.
"""
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
import json
import math
from pathlib import Path
import statistics
import sys

RESULTS = Path(__file__).resolve().parents[1] / "results"
EVAL_PAIRS = ("8", "12", "16", "24")

EXPECTED_MAIN = {
    "gdn-1L": (64104, "2.3010", {"8": "17.19", "12": "12.30", "16": "10.16", "24": "8.79"}),
    "attn-1L": (59424, "2.2888", {"8": "21.48", "12": "17.97", "16": "12.30", "24": "13.09"}),
    "gdn-2L": (118768, "2.2392", {"8": "18.16", "12": "11.72", "16": "10.55", "24": "9.57"}),
    "attn-2L": (109408, "0.0010", {"8": "100.00", "12": "64.26", "16": "45.70", "24": "32.03"}),
}

EXPECTED_CONV4_S0 = {
    "gdn-conv4-1L": (65064, "0.0083", {"8": "99.61", "12": "92.77", "16": "83.20", "24": "65.04"}),
    "gdn-conv4-2L": (120688, "0.0027", {"8": "100.00", "12": "97.27", "16": "93.75", "24": "78.71"}),
}

EXPECTED_CONV4_N3 = {
    "gdn-conv4-1L": (
        ("0.0125", "0.0021"),
        {"8": ("98.96", "0.56"), "12": ("93.88", "1.51"),
         "16": ("85.35", "2.76"), "24": ("67.32", "3.62")},
    ),
    "gdn-conv4-2L": (
        ("0.0187", "0.0130"),
        {"8": ("98.70", "1.30"), "12": ("92.25", "5.01"),
         "16": ("85.68", "6.14"), "24": ("68.23", "8.43")},
    ),
}

EXPECTED_CONV4_N5 = {
    "gdn-conv4-2L": (
        ("0.0236", "0.0102"),
        {"8": ("98.91", "0.73"), "12": ("91.88", "3.01"),
         "16": ("84.18", "3.65"), "24": ("67.42", "4.85")},
    ),
    "gdn-conv4-1L": (
        ("0.0227", "0.0085"),
        {"8": ("98.83", "0.32"), "12": ("92.85", "1.26"),
         "16": ("84.30", "1.90"), "24": ("66.60", "2.04")},
    ),
}

EXPECTED_PAIRED_1L_MINUS_2L = (
    ("-0.0009", "0.0143"),
    {"8": ("-0.08", "0.46"), "12": ("0.98", "2.41"),
     "16": ("0.12", "3.04"), "24": ("-0.82", "4.10")},
)

EXPECTED_NOPE_AGG = (
    61928,
    ("0.0620", "0.0305"),
    {"8": ("99.28", "0.46"), "12": ("96.16", "0.52"),
     "16": ("89.84", "2.20"), "24": ("73.63", "1.86")},
)

EXPECTED_NOPE_SEEDS = {
    0: ("0.0090", {"8": "99.41", "12": "96.68", "16": "92.77", "24": "76.95"}),
    1: ("0.1147", {"8": "98.44", "12": "95.12", "16": "85.55", "24": "70.51"}),
    2: ("0.0623", {"8": "100.00", "12": "96.68", "16": "91.21", "24": "73.44"}),
}


def fmt(x: float, places: int, rounding) -> str:
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(x)).quantize(q, rounding=rounding))


def mean_se(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def load_json(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        raise FileNotFoundError(f"missing raw output: {path}")
    return json.loads(path.read_text())


def verify() -> tuple[int, list[str], list[str]]:
    r3 = load_json("round3.json")
    rc4 = load_json("round3_conv4.json")
    rnope = load_json("round3_conv4_nope.json")

    fails: list[str] = []
    ties: list[str] = []
    checks = 0

    def cmp(label: str, raw: float, places: int, expected: str) -> None:
        nonlocal checks
        checks += 1
        got = fmt(raw, places, ROUND_HALF_UP)
        if got != fmt(raw, places, ROUND_HALF_EVEN):
            ties.append(f"{label}: raw={raw!r} half-up={got}")
        if got != expected:
            fails.append(f"{label}: recomputed {got} != README {expected}")

    def cmp_int(label: str, got: int, expected: int) -> None:
        nonlocal checks
        checks += 1
        if got != expected:
            fails.append(f"{label}: recomputed {got} != README {expected}")

    # 1. Main round-3 table
    main_runs = {r["name"]: r for r in r3["runs"]}
    for name, (exp_params, exp_loss, exp_accs) in EXPECTED_MAIN.items():
        r = main_runs[name]
        cmp_int(f"main {name} params", r["params"], exp_params)
        cmp(f"main {name} loss", r["loss"], 4, exp_loss)
        for p in EVAL_PAIRS:
            cmp(f"main {name} p={p}", r["accs"][p] * 100, 2, exp_accs[p])

    # Index conv4 runs by (model, seed)
    c4: dict[str, dict[int, dict]] = {"gdn-conv4-1L": {}, "gdn-conv4-2L": {}}
    for r in rc4["runs"]:
        c4[r["name"]][0] = r
    for s_str, rows in rc4["per_seed_runs"].items():
        for r in rows:
            c4[r["name"]][int(s_str)] = r

    # 2. Conv4 seed-0 table
    for name, (exp_params, exp_loss, exp_accs) in EXPECTED_CONV4_S0.items():
        r = c4[name][0]
        cmp_int(f"conv4-s0 {name} params", r["params"], exp_params)
        cmp(f"conv4-s0 {name} loss", r["loss"], 4, exp_loss)
        for p in EVAL_PAIRS:
            cmp(f"conv4-s0 {name} p={p}", r["accs"][p] * 100, 2, exp_accs[p])

    # 3. Conv4 n=3 (seeds 0-2) and n=5 (seeds 0-4) aggregates
    for tag, seeds, expected_map in (
        ("conv4-n3", [0, 1, 2], EXPECTED_CONV4_N3),
        ("conv4-n5", [0, 1, 2, 3, 4], EXPECTED_CONV4_N5),
    ):
        for name, ((elm, else_), exp_accs) in expected_map.items():
            lm, lse = mean_se([c4[name][s]["loss"] for s in seeds])
            cmp(f"{tag} {name} loss mean", lm, 4, elm)
            cmp(f"{tag} {name} loss se", lse, 4, else_)
            for p in EVAL_PAIRS:
                am, ase = mean_se([c4[name][s]["accs"][p] * 100 for s in seeds])
                em, ese = exp_accs[p]
                cmp(f"{tag} {name} p={p} mean", am, 2, em)
                cmp(f"{tag} {name} p={p} se", ase, 2, ese)

    # 4. Conv4 paired-seed 1L - 2L (seeds 0-4)
    (elm, else_), exp_paired = EXPECTED_PAIRED_1L_MINUS_2L
    lm, lse = mean_se([c4["gdn-conv4-1L"][s]["loss"] - c4["gdn-conv4-2L"][s]["loss"]
                       for s in range(5)])
    cmp("conv4-paired loss mean", lm, 4, elm)
    cmp("conv4-paired loss se", lse, 4, else_)
    for p in EVAL_PAIRS:
        am, ase = mean_se([
            (c4["gdn-conv4-1L"][s]["accs"][p] - c4["gdn-conv4-2L"][s]["accs"][p]) * 100
            for s in range(5)
        ])
        em, ese = exp_paired[p]
        cmp(f"conv4-paired p={p} mean", am, 2, em)
        cmp(f"conv4-paired p={p} se", ase, 2, ese)

    # 5. Conv4 1L NoPE (seeds 0-2) aggregate + per-seed rows
    nope_runs = {int(s): rows[0] for s, rows in rnope["per_seed_runs"].items()}
    exp_params, (elm, else_), exp_nope_accs = EXPECTED_NOPE_AGG
    cmp_int("conv4-nope params", nope_runs[0]["params"], exp_params)
    lm, lse = mean_se([nope_runs[s]["loss"] for s in (0, 1, 2)])
    cmp("conv4-nope loss mean", lm, 4, elm)
    cmp("conv4-nope loss se", lse, 4, else_)
    for p in EVAL_PAIRS:
        am, ase = mean_se([nope_runs[s]["accs"][p] * 100 for s in (0, 1, 2)])
        em, ese = exp_nope_accs[p]
        cmp(f"conv4-nope p={p} mean", am, 2, em)
        cmp(f"conv4-nope p={p} se", ase, 2, ese)
    for s, (exp_loss, exp_accs) in EXPECTED_NOPE_SEEDS.items():
        cmp(f"conv4-nope s{s} loss", nope_runs[s]["loss"], 4, exp_loss)
        for p in EVAL_PAIRS:
            cmp(f"conv4-nope s{s} p={p}", nope_runs[s]["accs"][p] * 100, 2, exp_accs[p])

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
