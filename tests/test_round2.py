"""Tests for the round-2 raw-output and table-recompute helpers."""
import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


round2 = _load("round2")
round2_table = _load("round2_table")


def test_committed_raw_outputs_cover_all_round2_runs():
    for name, cfg in round2.RUNS.items():
        json_path = ROOT / "results" / f"round2_{name}.json"
        csv_path = ROOT / "results" / f"round2_{name}.csv"
        assert json_path.exists(), f"missing {json_path}"
        assert csv_path.exists(), f"missing {csv_path}"
        payload = json.loads(json_path.read_text())
        assert payload["name"] == name
        assert payload["steps"] == cfg.get("steps", 1200)
        assert payload["n_pairs"] == cfg.get("n_pairs", 8)
        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["name"] == name


def test_save_raw_writes_json_and_csv(tmp_path):
    sample = {
        "name": "dummy",
        "params": 100,
        "steps": 10,
        "lr": 0.003,
        "layers": 1,
        "d_model": 64,
        "heads": 4,
        "alpha0": 0.5,
        "beta0": 0.5,
        "n_pairs": 8,
        "schedule": "constant",
        "loss": 2.5,
        "acc": 0.125,
        "seconds": 1.0,
        "gates": "a=0.500 b=0.500",
    }
    round2.save_raw(sample, tmp_path)
    assert json.loads((tmp_path / "round2_dummy.json").read_text()) == sample
    with (tmp_path / "round2_dummy.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["name"] == "dummy"


def test_round2_table_recomputes_with_zero_failures():
    checks, fails, ties = round2_table.verify()
    assert checks == 34
    assert fails == []
    assert ties == []
