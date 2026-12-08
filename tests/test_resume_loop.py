# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json
from pathlib import Path

from scripts.benchmarks.resume import load_predictions, run_resume_loop


def test_resume_loop_skips_ids_already_written(tmp_path: Path) -> None:
    prediction = tmp_path / "prediction.json"
    prediction.write_text(json.dumps({"a": "SELECT 1;"}), encoding="utf-8")
    seen: list[str] = []

    def generate(item: dict[str, object]) -> str:
        question = item["question"]
        assert isinstance(question, str)
        seen.append(question)
        return f"SELECT '{question}';"

    items = [
        {"id": "a", "question": "already done"},
        {"id": "b", "question": "new"},
        {"id": "", "question": "missing id"},
    ]
    run_resume_loop(items, str(prediction), generate, start_message="Starting benchmark...")

    assert seen == ["new"]
    saved = load_predictions(str(prediction))
    assert saved["a"] == "SELECT 1;"
    assert saved["b"] == "SELECT 'new';"
    assert "missing id" not in saved.values()
