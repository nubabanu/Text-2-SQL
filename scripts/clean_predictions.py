# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

import argparse
import json
import re
from pathlib import Path

FENCE_SQL_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)\s*```", re.DOTALL)
CTE_HEAD_RE = re.compile(
    r"\bwith\s+(?:recursive\s+)?(?:\w+|\"[^\"]+\"|'[^']+'|`[^`]+`|\[[^\]]+\])\s*(?:\([^)]*\)\s*)?as\s*\(",
    re.IGNORECASE,
)
QUERY_START_RE = re.compile(
    r"\b(?:with\s+(?:recursive\s+)?(?:\w+|\"[^\"]+\"|'[^']+'|`[^`]+`|\[[^\]]+\])\s*(?:\([^)]*\)\s*)?as\s*\(|select\b)",
    re.IGNORECASE,
)


def _slice_from_query_start(text: str) -> str:
    matches = list(QUERY_START_RE.finditer(text))
    if not matches:
        return ""

    cte_matches = list(CTE_HEAD_RE.finditer(text))
    if cte_matches:
        last_cte = cte_matches[-1]
        between = text[last_cte.start() : matches[-1].start()]
        if ";" not in between:
            return text[last_cte.start() :].split("```", 1)[0].strip()

    return text[matches[-1].start() :].split("```", 1)[0].strip()


def extract_sql_cleverly(raw_text: str) -> str:
    """Extract the final SQL query from raw model output (fenced blocks, CoT text, or bare SQL)."""
    for block in reversed(FENCE_SQL_RE.findall(raw_text)):
        extracted = _slice_from_query_start(block.strip())
        if extracted:
            return extracted

    return _slice_from_query_start(raw_text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strip markdown fences and commentary from predicted SQL JSON."
    )
    parser.add_argument("--input", default="input/res/prediction.json", help="Raw prediction JSON path")
    parser.add_argument(
        "--output",
        default="evaluation_data/prediction_cleaned.json",
        help="Cleaned prediction JSON output path",
    )
    parser.add_argument(
        "--baseline", default="", help="Optional baseline cleaned JSON path to compare recovery count"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    try:
        predictions = json.loads(input_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"ERROR: The file was not found at {input_path}")
        return
    except json.JSONDecodeError:
        print(f"ERROR: The file at {input_path} is not a valid JSON file.")
        return

    baseline_data = {}
    if args.baseline and Path(args.baseline).exists():
        baseline_data = json.loads(Path(args.baseline).read_text(encoding="utf-8"))

    cleaned_predictions = {}
    queries_recovered = 0
    for question_id, generated_text in predictions.items():
        cleaned_sql = extract_sql_cleverly(generated_text)
        cleaned_predictions[question_id] = cleaned_sql
        if baseline_data and not baseline_data.get(question_id, "") and cleaned_sql:
            queries_recovered += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(cleaned_predictions, indent=2) + "\n", encoding="utf-8")
    if baseline_data:
        print(f"Cleaned {len(cleaned_predictions)} predictions ({queries_recovered} newly recovered).")


if __name__ == "__main__":
    main()
