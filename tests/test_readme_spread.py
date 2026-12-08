# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""The opening must carry the precision difference and the rerun spread, and the 4-bit gap must fit inside it."""

from __future__ import annotations

import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"
RUNS = (28.75, 30.09, 31.42)


def _opening(text: str) -> str:
    return text.split("## Results at a glance", 1)[0]


def _best_scores(text: str) -> dict[tuple[str, str], float]:
    scores: dict[tuple[str, str], float] = {}
    in_table = False
    for line in text.splitlines():
        if line.startswith("| Model |"):
            in_table = True
            continue
        if not in_table:
            continue
        if not line.startswith("|") or line.startswith("|---"):
            if scores:
                break
            continue
        cells = [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]
        match = re.search(r"(\d+\.\d+)", cells[2])
        if match is None:
            raise AssertionError(f"no Execution F1 in {line}")
        scores[(cells[0], cells[1])] = float(match.group(1))
    return scores


def test_opening_states_the_precision_difference_and_the_rerun_spread() -> None:
    opening = _opening(README.read_text(encoding="utf-8"))
    assert "Q8_0" in opening
    assert "26.93 %" in opening
    assert "31.61 %" in opening
    assert "precisions differ" in opening
    assert re.search(r"28\.75 %,\s*30\.09 % and 31\.42 %", opening)


def test_reported_four_bit_gap_is_inside_the_three_run_spread() -> None:
    text = README.read_text(encoding="utf-8")
    scores = _best_scores(text)
    f16 = scores[("Arctic-Text2SQL-R1", "7B, f16")]
    q4 = scores[("Arctic-Text2SQL-R1", "7B, Q4_K_S")]
    gap = round(f16 - q4, 2)
    assert gap == 1.33
    spread = round(max(RUNS) - min(RUNS), 2)
    assert gap <= spread
    assert scores[("OmniSQL", "14B, Q8_0")] == 26.93
    seven_b = next(
        precision
        for (model, precision), score in scores.items()
        if model == "OmniSQL" and score == 31.61
    )
    assert "Q8_0" not in seven_b
