# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import re


def extract_relevant_table_names(question: str, schema_statements: list[str]) -> set[str]:
    table_names: list[str] = []
    for stmt in schema_statements:
        match = re.search(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?([^\s(]+)", stmt, re.IGNORECASE)
        if match:
            table_names.append(match.group(1).strip('"`[]'))

    question_lower = question.lower()
    return {table for table in table_names if table.lower() in question_lower}


def get_pruned_schema(schema_sql: str, question: str) -> str:
    try:
        schema_statements = re.findall(r"CREATE TABLE[\s\S]+?;", schema_sql, re.IGNORECASE)
        relevant_tables = extract_relevant_table_names(question, schema_statements)
        pruned_statements: list[str] = []
        for stmt in schema_statements:
            match = re.search(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?([^\s(]+)", stmt, re.IGNORECASE)
            if match and match.group(1).strip('"`[]') in relevant_tables:
                pruned_statements.append(stmt)
        print(f"Pruned schema contains {len(pruned_statements)} tables for question: {question}")
        return "\n\n".join(pruned_statements)
    except (re.error, TypeError, ValueError) as exc:
        print(f"Failed to retrieve pruned schema: {exc}")
        return ""
