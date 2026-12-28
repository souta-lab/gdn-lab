"""Tests for the sequence-length sweep CLI (scripts/length_sweep.py)."""
import csv
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "length_sweep",
    Path(__file__).resolve().parents[1] / "scripts" / "length_sweep.py",
)
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)


def test_parse_int_list():
    assert sweep.parse_int_list("4,8,16") == [4, 8, 16]
    assert sweep.parse_int_list("8") == [8]


def test_run_grid_covers_all_models():
    assert set(sweep.RUNS) == {"gdn-1L", "attn-1L", "gdn-2L", "attn-2L"}
    for pairs in sweep.TRAIN_PAIRS + sweep.EVAL_PAIRS:
        assert 1 <= pairs <= sweep.MAX_PAIRS


def test_run_one_tiny_produces_csv_shaped_rows():
    rows = sweep.run_one(("gdn-1L", 4, 2, [4, 8], 16, 0))
    assert [r["eval_pairs"] for r in rows] == [4, 8]
    for row in rows:
        assert list(row) == sweep.CSV_FIELDS
        assert row["model"] == "gdn-1L"
        assert row["block"] == "gdn"
        assert row["train_seq_len"] == 9
        assert row["eval_seq_len"] == 2 * row["eval_pairs"] + 1
        assert 0.0 <= row["accuracy"] <= 1.0
        assert row["eval_seed"] == 1000 + row["eval_pairs"]


def test_cli_writes_csv_and_json_deterministically(tmp_path):
    csv_path = tmp_path / "sweep.csv"
    json_path = tmp_path / "sweep.json"
    sweep.main([
        "--runs", "gdn-1L,attn-1L",
        "--train-pairs", "4",
        "--eval-pairs", "4,8",
        "--steps", "2",
        "--eval-n", "16",
        "--seed", "0",
        "--csv-out", str(csv_path),
        "--json-out", str(json_path),
    ])
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == sweep.CSV_FIELDS
        rows = list(reader)
    assert len(rows) == 4
    assert [(r["model"], r["eval_pairs"]) for r in rows] == [
        ("attn-1L", "4"),
        ("attn-1L", "8"),
        ("gdn-1L", "4"),
        ("gdn-1L", "8"),
    ]
    payload = json.loads(json_path.read_text())
    assert payload["config"]["seed"] == 0
    assert len(payload["rows"]) == 4
