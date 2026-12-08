# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from functools import lru_cache
import re
from typing import Any

import numpy as np

IGNORED_KEYWORDS = {"PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "KEY", "CONSTRAINT"}


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def create_table_descriptions(schema_statements: list[str]) -> list[tuple[str, str, str]]:
    table_info: list[tuple[str, str, str]] = []
    for stmt in schema_statements:
        match = re.search(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?([^\s(]+)", stmt, re.IGNORECASE)
        if not match:
            continue

        table_name = match.group(1).strip('"`[]')
        columns_match = re.search(r"\((.*)\)", stmt, re.DOTALL)
        if columns_match:
            columns_text = columns_match.group(1)
            columns = re.findall(r"(\w+)\s+(\w+)", columns_text)
            column_names = [col[0] for col in columns if col[0].upper() not in IGNORED_KEYWORDS]
            description = f"Table {table_name} contains columns: {', '.join(column_names)}"
            table_info.append((table_name, stmt, description))

    return table_info


def extract_foreign_key_relationships(schema_statements: list[str]) -> dict[str, list[str]]:
    relationships: dict[str, list[str]] = {}
    for stmt in schema_statements:
        match = re.search(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?([^\s(]+)", stmt, re.IGNORECASE)
        if not match:
            continue

        table_name = match.group(1).strip('"`[]')
        fk_matches = [
            ref.strip('"`[]')
            for ref in re.findall(r"FOREIGN KEY.*?REFERENCES\s+([^\s(]+)", stmt, re.IGNORECASE)
        ]
        if fk_matches:
            relationships[table_name] = fk_matches

    return relationships


def get_related_tables(selected_tables: set[str], relationships: dict[str, list[str]]) -> set[str]:
    related = set(selected_tables)
    for table in selected_tables:
        if table in relationships:
            related.update(relationships[table])

    for table, refs in relationships.items():
        if any(ref in selected_tables for ref in refs):
            related.add(table)

    return related


@lru_cache(maxsize=4)
def _build_schema_index(
    schema_sql: str,
    model_name: str = "all-MiniLM-L6-v2",
) -> tuple[list[tuple[str, str, str]], np.ndarray, dict[str, list[str]]] | None:
    schema_statements = re.findall(r"CREATE TABLE[\s\S]+?;", schema_sql, re.IGNORECASE)
    if not schema_statements:
        return None

    table_info = create_table_descriptions(schema_statements)
    if not table_info:
        return None

    model = get_embedding_model(model_name)
    table_descriptions = [desc for _, _, desc in table_info]
    table_embeddings = np.asarray(model.encode(table_descriptions, convert_to_numpy=True), dtype=np.float32)
    relationships = extract_foreign_key_relationships(schema_statements)
    return table_info, table_embeddings, relationships


def get_pruned_schema_vector(
    schema_sql: str,
    question: str,
    *,
    top_k: int = 5,
    threshold: float = 0.3,
    include_related: bool = True,
    model_name: str = "all-MiniLM-L6-v2",
) -> str:
    try:
        indexed = _build_schema_index(schema_sql, model_name=model_name)
        if indexed is None:
            print("No CREATE TABLE statements found in schema")
            return ""

        table_info, table_embeddings, relationships = indexed
        model = get_embedding_model(model_name)
        question_embedding = np.asarray(model.encode(question, convert_to_numpy=True), dtype=np.float32)

        denom = np.linalg.norm(table_embeddings, axis=1) * np.linalg.norm(question_embedding)
        similarities = np.divide(
            np.dot(table_embeddings, question_embedding),
            denom,
            out=np.zeros(len(table_info), dtype=np.float32),
            where=denom > 0,
        )

        sorted_indices = np.argsort(similarities)[::-1]
        selected_tables: list[str] = []
        selected_set: set[str] = set()
        similarity_info: list[str] = []

        for idx in sorted_indices:
            if float(similarities[idx]) < threshold or len(selected_set) >= top_k:
                break
            table_name, _, _ = table_info[int(idx)]
            if table_name not in selected_set:
                selected_tables.append(table_name)
                selected_set.add(table_name)
                similarity_info.append(f"{table_name} (similarity: {similarities[idx]:.3f})")

        if include_related and selected_set:
            all_tables = get_related_tables(selected_set, relationships)
            new_tables = sorted(all_tables - selected_set)
            if new_tables:
                similarity_info.append(f"+ {len(new_tables)} related tables: {', '.join(new_tables)}")
                selected_tables.extend(new_tables)

        table_name_to_stmt = {name: stmt for name, stmt, _ in table_info}
        pruned_statements = [
            table_name_to_stmt[name] for name in selected_tables if name in table_name_to_stmt
        ]

        print(f"Pruned schema contains {len(pruned_statements)} tables for question: '{question}'")
        if similarity_info:
            print(f"Selected: {', '.join(similarity_info)}")

        return "\n\n".join(pruned_statements)
    except (OSError, RuntimeError, ValueError, TypeError, ImportError) as exc:
        print(f"Failed to retrieve pruned schema: {exc}")
        return ""


def select_vector_schema(schema_sql: str, question: str) -> str:
    """Pruned schema, or the full schema when pruning returns nothing."""
    pruned = get_pruned_schema_vector(schema_sql, question)
    return pruned if pruned else schema_sql
