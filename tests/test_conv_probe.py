"""Tests for the conv_probe raw-output / table-recompute helpers."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "conv_probe_table", ROOT / "scripts" / "conv_probe_table.py")
table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(table)


def test_mean_se_is_sample_sd_over_sqrt_n():
    mean, se = table.mean_se([2.714807, 2.880150, 3.019994])
    assert f"{mean:.4f} ± {se:.4f}" == "2.8717 ± 0.0882"


def test_committed_raw_outputs_cover_all_kernels_and_seeds():
    for k in table.KERNELS:
        for s in table.SEEDS:
            path = ROOT / "results" / f"conv_probe_k{k}_seed{s}.json"
            payload = json.loads(path.read_text())
            assert payload["config"]["seed"] == s
            assert payload["config"]["conv_kernel_size"] == k
            rows = {r["conv_kernel_size"]: r for r in payload["results"]}
            assert rows[0]["params"] == 62056
            assert rows[k]["held_out_accuracy"] > rows[0]["held_out_accuracy"]
