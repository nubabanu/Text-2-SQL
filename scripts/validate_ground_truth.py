# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import argparse
import json
import sqlite3
from pathlib import Path


def validate_ground_truth_queries(
    db_path: Path = Path("evaluation_data/mimic_iv.sqlite"),
    ground_truth_file: Path = Path("evaluation_data/annotated.json"),
) -> dict[str, object]:
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found at '{db_path}'")
    if not ground_truth_file.exists():
        raise FileNotFoundError(f"Ground truth file not found at '{ground_truth_file}'")

    data = json.loads(ground_truth_file.read_text(encoding="utf-8"))
    total_queries = 0
    successful_queries = 0
    failed_queries: list[dict[str, str]] = []

    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        cursor = conn.cursor()
        for i, item in enumerate(data):
            query_id = item.get("id")
            query_sql = item.get("query")
            if not query_id or not query_sql or query_sql == "null":
                continue

            total_queries += 1
            try:
                cursor.execute(query_sql)
                successful_queries += 1
                print(".", end="", flush=True)
            except sqlite3.Error as exc:
                failed_queries.append({"id": str(query_id), "query": str(query_sql), "error": str(exc)})
                print("F", end="", flush=True)

            if (i + 1) % 100 == 0:
                print(f"  ({i + 1}/{len(data)})")
    finally:
        conn.close()

    print(f"\nExecuted {successful_queries}/{total_queries} answerable ground-truth queries.")
    for failure in failed_queries:
        print(f"ID: {failure['id']}\n  Query: {failure['query']}\n  Error: {failure['error']}\n")

    return {"total": total_queries, "successful": successful_queries, "failed": failed_queries}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute every answerable gold SQL query against the SQLite database."
    )
    parser.add_argument("--db", type=Path, default=Path("evaluation_data/mimic_iv.sqlite"))
    parser.add_argument("--ground-truth", type=Path, default=Path("evaluation_data/annotated.json"))
    args = parser.parse_args()
    validate_ground_truth_queries(args.db, args.ground_truth)


if __name__ == "__main__":
    main()
