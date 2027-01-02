"""Coverage for the chunkwise benchmark artifact (T02) and for
scripts/conv_probe_table.py: table rendering (T05) and the verify()
half-up tie check (T06).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from conv_probe_table import format_table, round_half_up, verify

ROOT = Path(__file__).resolve().parents[1]


def test_t02_bench_chunkwise_json_internal_consistency():
    """T02: every row of results/bench_chunkwise.json is self-consistent:
    speedups are the recurrent/chunkwise ratios and fp32 diffs stay tiny."""
    data = json.loads((ROOT / "results" / "bench_chunkwise.json").read_text())
    cfg = data["config"]
    assert cfg["seq_lens"] and cfg["chunk_sizes"]
    assert len(data["rows"]) == len(cfg["seq_lens"]) * len(cfg["chunk_sizes"])
    for row in data["rows"]:
        assert row["seq_len"] in cfg["seq_lens"]
        assert row["chunk_size"] in cfg["chunk_sizes"]
        # JSON stores speedups rounded to 2 decimals (half-up).
        assert str(round_half_up(row["rec_fwd_ms"] / row["chk_fwd_ms"])) == \
            str(round_half_up(row["fwd_speedup"]))
        assert str(round_half_up(row["rec_fb_ms"] / row["chk_fb_ms"])) == \
            str(round_half_up(row["fb_speedup"]))
        assert 0 <= row["max_out_diff_fp32"] < 1e-5
        assert 0 <= row["max_state_diff_fp32"] < 1e-5


def test_t02_bench_chunkwise_readme_table_matches_json():
    """T02: the README benchmark table reproduces bench_chunkwise.json
    under half-up rounding to 2 decimals."""
    data = json.loads((ROOT / "results" / "bench_chunkwise.json").read_text())
    readme = (ROOT / "README.md").read_text()
    rows = {}
    for line in readme.splitlines():
        m = re.match(r"\| (\d+) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)x \|"
                     r" ([\d.]+) \| ([\d.]+) \| ([\d.]+)x \| ([\d.e-]+) \|", line)
        if m:
            rows[(int(m.group(1)), int(m.group(2)))] = m.groups()[2:]
    assert len(rows) == len(data["rows"])
    for row in data["rows"]:
        cells = rows[(row["seq_len"], row["chunk_size"])]
        expected = [
            row["rec_fwd_ms"], row["chk_fwd_ms"], row["fwd_speedup"],
            row["rec_fb_ms"], row["chk_fb_ms"], row["fb_speedup"],
            max(row["max_out_diff_fp32"], row["max_state_diff_fp32"]),
        ]
        for cell, value in zip(cells[:-1], expected[:-1]):
            # README cells are the JSON values at 2 decimals. The JSON
            # values are themselves rounded, so an exact .xx5 tie in the
            # stored decimal may have been printed from the raw double on
            # either side of the tie; allow half a cent of slack.
            assert abs(float(cell) - value) <= 0.0051, (cell, value)
        # The diff column uses 3 significant figures (e.g. 2.68e-07):
        # the cell must be the value rounded to that precision.
        import math
        diff = expected[-1]
        unit = 10 ** (math.floor(math.log10(diff)) - 2)
        assert abs(float(cells[-1]) - diff) <= unit / 2 + 1e-18


def test_t05_conv_probe_table_format():
    """T05: format_table renders the conv-probe header and rows."""
    rows = [("GDN (no conv)", 12345, 0.123456, 0.5),
            ("GDN (conv4)", 13000, 0.1, 0.625)]
    table = format_table(rows)
    lines = table.splitlines()
    assert lines[0] == "model | params | final train loss | held-out accuracy"
    assert lines[2] == "GDN (no conv) | 12,345 | 0.1235 | 50.00%"
    assert lines[3] == "GDN (conv4) | 13,000 | 0.1000 | 62.50%"
    assert verify(rows, table) == []


def test_t06_verify_half_up_tie_check():
    """T06: verify() applies the half-up tie rule: an exact .xx5 tie rounds
    away from zero, so a banker's-rounded table entry is flagged."""
    # 0.02675 * 100 = 2.675 exactly on the tie -> 2.68% half-up.
    rows = [("tie", 1, 0.0, 0.02675)]
    good = format_table(rows)
    assert "2.68%" in good
    assert verify(rows, good) == []
    bankers = good.replace("2.68%", "2.67%")
    problems = verify(rows, bankers)
    assert len(problems) == 1 and "half-up" in problems[0]
    assert str(round_half_up(2.675)) == "2.68"
    assert str(round_half_up(0.125)) == "0.13"
    assert str(round_half_up(0.124)) == "0.12"
