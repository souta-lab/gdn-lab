"""Tests for scripts/round3.py NoPE (--no-pos-emb) support (q-hobby-repos-0259)."""
import importlib.util
from pathlib import Path

import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "round3.py"
spec = importlib.util.spec_from_file_location("round3", SCRIPT)
round3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(round3)


def test_abs_model_has_position_table_and_conv4_params():
    block, layers = round3.RUNS["gdn-conv4-1L"]
    model = round3.LengthModel(block, layers)
    assert model.position is not None
    assert sum(p.numel() for p in model.parameters()) == 65_064


def test_nope_model_drops_position_table_and_params():
    block, layers = round3.RUNS["gdn-conv4-1L"]
    model = round3.LengthModel(block, layers, use_pos_emb=False)
    assert model.position is None
    # 65,064 - 49 positions * 64 dims = 61,928
    assert sum(p.numel() for p in model.parameters()) == 61_928
    tokens = torch.randint(0, 64, (2, 17))
    out = model(tokens)
    assert out.shape == (2, 32)


def test_round3_table_recomputes_all_followups():
    table_script = Path(__file__).resolve().parents[1] / "scripts" / "round3_table.py"
    tspec = importlib.util.spec_from_file_location("round3_table", table_script)
    round3_table = importlib.util.module_from_spec(tspec)
    tspec.loader.exec_module(round3_table)
    checks, fails, ties = round3_table.verify()
    assert checks == 112
    assert fails == []
    assert ties == []
