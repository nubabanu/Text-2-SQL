# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json
import random
import sqlite3


def get_dynamic_schema(db_path: str) -> str:
    try:
        conn = sqlite3.connect(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()

            schema_statements: list[str] = []
            for (table_name,) in tables:
                cursor.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?;",
                    (table_name,),
                )
                row = cursor.fetchone()
                if row and row[0]:
                    schema_statements.append(row[0])
        finally:
            conn.close()

        print(f"Dynamically retrieved schema for {len(tables)} tables.")
        return "\n\n".join(schema_statements)
    except sqlite3.Error as exc:
        print(f"Failed to retrieve dynamic schema: {exc}")
        return ""


def get_few_shot_examples(examples_path: str, k: int = 3) -> str:
    try:
        with open(examples_path, encoding="utf-8") as handle:
            examples = json.load(handle)

        k = min(k, len(examples))
        selected_examples = random.sample(examples, k)

        formatted_examples = [
            f"Question: {ex['question']}\nSQL: {ex['query']}"
            for ex in selected_examples
            if ex.get("question") and ex.get("query")
        ]

        print(f"Loaded {len(formatted_examples)} few-shot examples.")
        return "\n\n".join(formatted_examples)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"ERROR: Could not load few-shot examples from '{examples_path}': {exc}")
        return ""
