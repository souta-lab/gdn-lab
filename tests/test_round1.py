"""Tests for the round-1 raw-output and table-recompute helpers."""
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


train_recall = _load("train_recall")
overfit_probe = _load("overfit_probe")
round1_table = _load("round1_table")


def test_committed_raw_outputs_cover_all_round1_runs():
    stems = [
        ("round1_L1_s400_seed0", 1, 400),
        ("round1_L1_s2000_seed0", 1, 2000),
        ("round1_L2_s1200_seed0", 2, 1200),
    ]
    for stem, layers, steps in stems:
        json_path = ROOT / "results" / f"{stem}.json"
        csv_path = ROOT / "results" / f"{stem}.csv"
        assert json_path.exists(), f"missing {json_path}"
        assert csv_path.exists(), f"missing {csv_path}"
        payload = json.loads(json_path.read_text())
        assert payload["config"]["layers"] == layers
        assert payload["config"]["steps"] == steps
        assert [r["model"] for r in payload["results"]] == ["GDN", "Attention"]
        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert [r["model"] for r in rows] == ["GDN", "Attention"]

    overfit_json = ROOT / "results" / "round1_overfit_probe.json"
    overfit_csv = ROOT / "results" / "round1_overfit_probe.csv"
    assert overfit_json.exists()
    assert overfit_csv.exists()
    overfit_payload = json.loads(overfit_json.read_text())
    assert overfit_payload["first_100pct_step"] == 60
    with overfit_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    assert int(rows[0]["step"]) == 60


def test_train_recall_save_raw_writes_json_and_csv(tmp_path):
    sample = {
        "config": {"steps": 10, "layers": 1, "seed": 0},
        "parameter_ratio": 1.08,
        "results": [
            {
                "model": "GDN", "params": 100, "final_train_loss": 2.5,
                "held_out_accuracy": 0.125, "wall_clock_s": 1.0,
                "checkpoints": [{"step": 10, "train_loss": 2.5, "held_out_accuracy": 0.125}],
            },
            {
                "model": "Attention", "params": 92, "final_train_loss": 2.4,
                "held_out_accuracy": 0.15, "wall_clock_s": 0.5,
                "checkpoints": [{"step": 10, "train_loss": 2.4, "held_out_accuracy": 0.15}],
            },
        ],
    }
    prefix = tmp_path / "round1_dummy"
    train_recall.save_raw(sample, prefix)
    assert json.loads(prefix.with_suffix(".json").read_text()) == sample
    with prefix.with_suffix(".csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["model"] for r in rows] == ["GDN", "Attention"]


def test_overfit_probe_save_raw_writes_json_and_csv(tmp_path):
    sample = {
        "config": {"model": "GDN", "steps": 60},
        "first_100pct_step": 60,
        "wall_clock_s": 1.0,
        "checkpoints": [{"step": 60, "train_loss": 0.01, "train_acc": 1.0}],
    }
    prefix = tmp_path / "overfit_dummy"
    overfit_probe.save_raw(sample, prefix)
    assert json.loads(prefix.with_suffix(".json").read_text()) == sample
    with prefix.with_suffix(".csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert int(rows[0]["step"]) == 60


def test_round1_table_recomputes_with_zero_failures():
    checks, fails, ties = round1_table.verify()
    assert checks == 12
    assert fails == []
    assert ties == []
