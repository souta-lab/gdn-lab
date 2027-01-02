"""Markdown table rendering and verification for conv-probe style results.

`scripts/conv_probe.py` prints its comparison as a plain-text table whose
numbers are formatted with Python's round-half-even float formatting.  This
module renders the same rows as a Markdown table and provides `verify()` to
check a rendered table against the source rows using **round-half-up**
(the convention readers expect from printed tables): a value exactly on a
``.xx5`` tie rounds away from zero, so ``2.675`` renders as ``2.68``, not
the ``2.67`` that banker's rounding would produce.
"""
from decimal import ROUND_HALF_UP, Decimal

HEADER = "model | params | final train loss | held-out accuracy"
SEPARATOR = "--- | ---: | ---: | ---:"


def round_half_up(value: float, places: int = 2) -> Decimal:
    """Round ``value`` to ``places`` decimals, ties away from zero."""
    quantum = Decimal(1).scaleb(-places)
    return Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP)


def format_row(name: str, params: int, loss: float, accuracy: float) -> str:
    loss_s = f"{round_half_up(loss, 4):.4f}"
    acc_s = f"{round_half_up(accuracy * 100, 2):.2f}%"
    return f"{name} | {params:,} | {loss_s} | {acc_s}"


def format_table(rows) -> str:
    """Render ``(name, params, loss, accuracy)`` rows as a Markdown table."""
    lines = [HEADER, SEPARATOR]
    lines += [format_row(*row) for row in rows]
    return "\n".join(lines)


def verify(rows, table_text: str) -> list[str]:
    """Check ``table_text`` against source ``rows`` with half-up rounding.

    Returns a list of mismatch descriptions; an empty list means every data
    row in the table matches the half-up rendering of the source rows,
    including exact ``.xx5`` ties (the half-up tie check).
    """
    expected = [format_row(*row) for row in rows]
    actual = [
        line.strip()
        for line in table_text.splitlines()
        if line.strip() and not line.startswith(("model |", "--- |"))
    ]
    problems = []
    if len(actual) != len(expected):
        problems.append(f"row count: table has {len(actual)}, expected {len(expected)}")
    for i, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            problems.append(f"row {i}: table {got!r} != half-up {want!r}")
    return problems
