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
    assert set(sweep.RUNS) == {
        "gdn-1L", "attn-1L", "gdn-2L", "attn-2L",
        "gdn-conv4-1L", "gdn-conv4-2L",
    }
    for pairs in sweep.TRAIN_PAIRS + sweep.EVAL_PAIRS:
        assert 1 <= pairs <= sweep.MAX_PAIRS


def test_run_one_tiny_produces_csv_shaped_rows():
    rows = sweep.run_one(("gdn-1L", 4, 2, [4, 8], 16, 0))
    assert [r["eval_pairs"] for r in rows] == [4, 8]
    for row in rows:
        assert list(row) == sweep.CSV_FIELDS
        assert row["model"] == "gdn-1L"
        assert row["block"] == "gdn"
        assert row["pos_emb"] == "abs"
        assert row["train_seq_len"] == 9
        assert row["eval_seq_len"] == 2 * row["eval_pairs"] + 1
        assert 0.0 <= row["accuracy"] <= 1.0
        assert row["eval_seed"] == 1000 + row["eval_pairs"]


def test_run_one_conv4_tiny_produces_csv_shaped_rows():
    rows = sweep.run_one(("gdn-conv4-1L", 4, 2, [4, 8], 16, 0))
    assert [r["eval_pairs"] for r in rows] == [4, 8]
    for row in rows:
        assert list(row) == sweep.CSV_FIELDS
        assert row["model"] == "gdn-conv4-1L"
        assert row["block"] == "gdn"
        assert row["layers"] == 1
        assert row["pos_emb"] == "abs"
        assert row["params"] == 66_088
        assert row["train_seq_len"] == 9
        assert row["eval_seq_len"] == 2 * row["eval_pairs"] + 1
        assert 0.0 <= row["accuracy"] <= 1.0
        assert row["eval_seed"] == 1000 + row["eval_pairs"]

    block_2l, layers_2l = sweep.RUNS["gdn-conv4-2L"]
    model_2l = sweep.SweepModel(block_2l, layers_2l, seed=0, use_pos_emb=True)
    assert sum(p.numel() for p in model_2l.parameters()) == 121_712


def test_no_pos_emb_drops_position_parameter_and_matches_shape():
    block, layers = sweep.RUNS["attn-1L"]
    abs_model = sweep.SweepModel(block, layers, seed=0, use_pos_emb=True)
    nope_model = sweep.SweepModel(block, layers, seed=0, use_pos_emb=False)
    assert abs_model.position is not None
    assert nope_model.position is None
    abs_params = sum(p.numel() for p in abs_model.parameters())
    nope_params = sum(p.numel() for p in nope_model.parameters())
    assert abs_params - nope_params == (2 * sweep.MAX_PAIRS + 1) * sweep.D_MODEL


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
    assert all(r["pos_emb"] == "abs" for r in rows)
    assert [(r["model"], r["eval_pairs"]) for r in rows] == [
        ("attn-1L", "4"),
        ("attn-1L", "8"),
        ("gdn-1L", "4"),
        ("gdn-1L", "8"),
    ]
    payload = json.loads(json_path.read_text())
    assert payload["config"]["seed"] == 0
    assert payload["config"]["pos_emb"] == "abs"
    assert payload["config"]["use_pos_emb"] is True
    assert payload["config"]["conv_kernel_size"] == {"gdn-1L": 0, "attn-1L": 0}
    assert len(payload["rows"]) == 4


def test_rope_mode_drops_table_and_flags_attention_blocks():
    attn_block, layers = sweep.RUNS["attn-1L"]
    rope_model = sweep.SweepModel(attn_block, layers, seed=0, pos_mode="rope")
    nope_model = sweep.SweepModel(attn_block, layers, seed=0, use_pos_emb=False)
    assert rope_model.position is None
    assert rope_model.blocks[0].use_rope is True
    rope_params = sum(p.numel() for p in rope_model.parameters())
    nope_params = sum(p.numel() for p in nope_model.parameters())
    assert rope_params == nope_params


def test_rope_gdn_block_stays_table_free_without_rotary():
    gdn_block, layers = sweep.RUNS["gdn-1L"]
    rope_model = sweep.SweepModel(gdn_block, layers, seed=0, pos_mode="rope")
    assert rope_model.position is None
    assert not hasattr(rope_model.blocks[0], "use_rope")


def test_apply_rotary_depends_only_on_relative_offset():
    import torch
    from gdn_lab.attention import apply_rotary

    torch.manual_seed(0)
    # The same base vector at every position: only the rotation differs.
    q = torch.randn(1, 1, 1, 16).expand(1, 1, 8, 16).contiguous()
    k = torch.randn(1, 1, 1, 16).expand(1, 1, 8, 16).contiguous()
    qr = apply_rotary(q)
    kr = apply_rotary(k)
    # <R_t q, R_s k> must equal <R_{t+d} q, R_{s+d} k> for any shift d.
    for t, s, d in [(1, 3, 2), (0, 5, 2), (2, 2, 4)]:
        lhs = (qr[0, 0, t] * kr[0, 0, s]).sum()
        rhs = (qr[0, 0, t + d] * kr[0, 0, s + d]).sum()
        assert torch.allclose(lhs, rhs, atol=1e-5)
    # Position 0 is the identity rotation.
    assert torch.allclose(qr[0, 0, 0], q[0, 0, 0])


def test_cli_rope_and_subset_comparison_csv(tmp_path):
    abs_csv = tmp_path / "abs.csv"
    rope_csv = tmp_path / "rope.csv"
    rope_json = tmp_path / "rope.json"
    cmp_csv = tmp_path / "cmp.csv"
    common = [
        "--train-pairs", "4",
        "--eval-pairs", "4,8",
        "--steps", "2",
        "--eval-n", "16",
        "--seed", "0",
    ]
    # Baseline covers a wider grid (two models) than the rope run (one).
    sweep.main([*common, "--runs", "gdn-1L,attn-1L",
                "--csv-out", str(abs_csv)])
    sweep.main([
        *common,
        "--runs", "attn-1L",
        "--pos-mode", "rope",
        "--csv-out", str(rope_csv),
        "--json-out", str(rope_json),
        "--compare-with", str(abs_csv),
        "--compare-out", str(cmp_csv),
        "--compare-subset",
    ])
    with rope_csv.open(newline="") as f:
        rope_rows = list(csv.DictReader(f))
    assert len(rope_rows) == 2
    assert all(r["pos_emb"] == "rope" for r in rope_rows)
    payload = json.loads(rope_json.read_text())
    assert payload["config"]["pos_mode"] == "rope"
    assert payload["config"]["pos_emb"] == "rope"
    with cmp_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == sweep.compare_csv_fields("rope")
        cmp_rows = list(reader)
    assert len(cmp_rows) == 2
    assert all(r["model"] == "attn-1L" for r in cmp_rows)
    pos_table_params = (2 * sweep.MAX_PAIRS + 1) * sweep.D_MODEL
    for row in cmp_rows:
        assert int(row["abs_params"]) - int(row["rope_params"]) == pos_table_params


def test_cli_no_pos_emb_and_comparison_csv(tmp_path):
    abs_csv = tmp_path / "abs.csv"
    nope_csv = tmp_path / "nope.csv"
    nope_json = tmp_path / "nope.json"
    cmp_csv = tmp_path / "cmp.csv"
    common = [
        "--runs", "gdn-1L,attn-1L",
        "--train-pairs", "4",
        "--eval-pairs", "4,8",
        "--steps", "2",
        "--eval-n", "16",
        "--seed", "0",
    ]
    sweep.main([*common, "--csv-out", str(abs_csv)])
    sweep.main([
        *common,
        "--no-pos-emb",
        "--csv-out", str(nope_csv),
        "--json-out", str(nope_json),
        "--compare-with", str(abs_csv),
        "--compare-out", str(cmp_csv),
    ])
    with nope_csv.open(newline="") as f:
        nope_rows = list(csv.DictReader(f))
    assert len(nope_rows) == 4
    assert all(r["pos_emb"] == "none" for r in nope_rows)
    payload = json.loads(nope_json.read_text())
    assert payload["config"]["pos_emb"] == "none"
    assert payload["config"]["use_pos_emb"] is False

    with cmp_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == sweep.COMPARE_CSV_FIELDS
        cmp_rows = list(reader)
    assert len(cmp_rows) == 4
    pos_table_params = (2 * sweep.MAX_PAIRS + 1) * sweep.D_MODEL
    for row in cmp_rows:
        assert int(row["abs_params"]) - int(row["nope_params"]) == pos_table_params
        expected_delta = round(float(row["nope_accuracy"]) - float(row["abs_accuracy"]), 6)
        assert float(row["delta_accuracy"]) == expected_delta


def test_run_one_multi_stage_curriculum_tiny():
    # 6 steps over stages (4, 8, 16): equal spans of 2 steps each.
    rows = sweep.run_one(("attn-2L", 16, 6, [4, 16], 16, 0,
                          "nope", "constant", sweep.WARMUP_STEPS, None,
                          (4, 8, 16)))
    assert len(rows) == 2
    assert all(r["train_pairs"] == 16 and r["steps"] == 6 for r in rows)


def test_run_one_multi_stage_rejects_bad_stages():
    import pytest
    with pytest.raises(ValueError):
        sweep.run_one(("attn-2L", 16, 6, [16], 16, 0,
                       "nope", "constant", sweep.WARMUP_STEPS, None,
                       (8, 4, 16)))
    with pytest.raises(ValueError):
        sweep.run_one(("attn-2L", 16, 6, [16], 16, 0,
                       "nope", "constant", sweep.WARMUP_STEPS, None,
                       (4, 8, 12)))


def test_run_one_unequal_stage_spans_tiny():
    # 6 steps over stages (4, 8, 16) with spans (1, 2, 3).
    rows = sweep.run_one(("attn-2L", 16, 6, [4, 16], 16, 0,
                          "nope", "constant", sweep.WARMUP_STEPS, None,
                          (4, 8, 16), (1, 2, 3)))
    assert len(rows) == 2
    assert all(r["steps"] == 6 for r in rows)


def test_run_one_unequal_stage_spans_rejects_bad_spans():
    import pytest
    with pytest.raises(ValueError):  # sum != steps
        sweep.run_one(("attn-2L", 16, 6, [16], 16, 0,
                       "nope", "constant", sweep.WARMUP_STEPS, None,
                       (4, 8, 16), (1, 2, 2)))
    with pytest.raises(ValueError):  # wrong count
        sweep.run_one(("attn-2L", 16, 6, [16], 16, 0,
                       "nope", "constant", sweep.WARMUP_STEPS, None,
                       (4, 8, 16), (3, 3)))
