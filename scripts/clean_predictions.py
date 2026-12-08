# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import argparse
from collections.abc import Iterator
import json
import re
from pathlib import Path

FENCE_SQL_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)\s*```", re.DOTALL)
CTE_HEAD_RE = re.compile(
    r"\bwith\s+(?:recursive\s+)?(?:\w+|\"[^\"]+\"|'[^']+'|`[^`]+`|\[[^\]]+\])"
    r"\s*(?:\([^)]*\)\s*)?as(?:\s+(?:not\s+)?materialized)?\s*\(",
    re.IGNORECASE,
)
SQL_TOKEN_RE = re.compile(
    r"--[^\n]*"
    r"|/\*.*?\*/"
    r"|(?<![A-Za-z0-9_])'(?:''|[^'])*'"
    r'|"(?:""|[^"])*"'
    r"|`[^`]*`"
    r"|[();]"
    r"|\b[A-Za-z_][A-Za-z0-9_]*\b",
    re.DOTALL,
)
SET_OP_KEYWORDS = frozenset({"union", "intersect", "except"})
SET_OP_MODIFIERS = frozenset({"all", "distinct"})


def _iter_significant_tokens(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(start, token)`` for SQL tokens outside comments and quoted literals."""
    for match in SQL_TOKEN_RE.finditer(text):
        token = match.group(0)
        if token.startswith(("--", "/*")) or token[0] in ("'", '"', "`"):
            continue
        yield match.start(), token


def _find_outermost_query_start(text: str) -> int | None:
    """Return the character offset of the outermost start of the final SQL statement."""
    current_start: int | None = None
    paren_depth = 0
    in_cte = False
    expect_set_op_rhs = False
    skip_until = 0

    for start, token in _iter_significant_tokens(text):
        if start < skip_until:
            continue
        if token == "(":
            if current_start is not None:
                paren_depth += 1
            expect_set_op_rhs = False
            continue
        if token == ")":
            paren_depth = max(0, paren_depth - 1)
            expect_set_op_rhs = False
            continue
        if token == ";":
            if paren_depth == 0:
                in_cte = False
                expect_set_op_rhs = False
            continue
        if paren_depth > 0:
            continue

        word = token.lower()
        if word == "with" and (cte_match := CTE_HEAD_RE.match(text, start)) is not None:
            current_start = start
            in_cte = True
            expect_set_op_rhs = False
            paren_depth = 1
            skip_until = cte_match.end()
        elif word == "select":
            if current_start is None or not (in_cte or expect_set_op_rhs):
                current_start = start
            in_cte = False
            expect_set_op_rhs = False
        elif current_start is not None and word in SET_OP_KEYWORDS:
            expect_set_op_rhs = True
        elif not (expect_set_op_rhs and word in SET_OP_MODIFIERS):
            expect_set_op_rhs = False

    return current_start


def _slice_from_query_start(text: str) -> str:
    start = _find_outermost_query_start(text)
    if start is None:
        return ""
    return text[start:].split("```", 1)[0].strip()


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
