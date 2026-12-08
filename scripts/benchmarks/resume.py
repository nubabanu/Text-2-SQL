# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""One resume loop for every benchmark script.

Each strategy builds a single SQL string per question. Loading a partial
prediction file, skipping ids already written, and saving after every question
lives here so the scripts are not copies of that loop.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from prompts import build_benchmark_parser, build_completion_payload, render_prompt, resolve_template
from rag_components_with_schema_pruning import get_pruned_schema

Item = dict[str, Any]
Generate = Callable[[Item], str]
SERVER_FAILURE = "ERROR: Failed to get response from server."
PRUNED_FEW_SHOT_TEMPLATE = """### Instruction:
You are a SQL expert. Given a database schema and a question, your job is to write a syntactically correct SQL query. Below are some examples.

### Database Schema:
{important_tables}
{full_schema}

{few_shot_examples}
### Question:
{question}

### SQL:
"""


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure") and sys.stdout.encoding != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")


def parsed_benchmark_args(default_prediction: str, template: str) -> tuple[argparse.Namespace, str, str]:
    configure_stdout()
    parser = build_benchmark_parser(default_prediction)
    args = parser.parse_args()
    return args, resolve_template(args.prompt_variant, template), args.prediction_file


def read_text(path: str, label: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except FileNotFoundError:
        print(f"Error: {label} file not found at '{path}'")
        return None


def load_benchmark_items(path: str) -> list[Item] | None:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        print(f"Error: Benchmark file not found at '{path}'")
        return None
    if not isinstance(data, list):
        print(f"Error: Benchmark file is not a list: '{path}'")
        return None
    items: list[Item] = []
    for entry in data:
        if isinstance(entry, dict):
            items.append(entry)
    return items


def load_schema_and_benchmark(schema_path: str, benchmark_path: str) -> tuple[str, list[Item]] | None:
    schema = read_text(schema_path, "Schema")
    items = load_benchmark_items(benchmark_path)
    if schema is None or items is None:
        return None
    return schema, items


def load_predictions(path: str) -> dict[str, str]:
    if not os.path.exists(path):
        return {}
    print(f"Resuming from existing prediction file: {path}")
    try:
        with open(path, encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (json.JSONDecodeError, OSError):
        print("Warning: Could not read existing prediction file. Starting from scratch.")
        return {}
    if not isinstance(loaded, dict):
        print("Warning: Could not read existing prediction file. Starting from scratch.")
        return {}
    predictions: dict[str, str] = {}
    for key, value in loaded.items():
        predictions[str(key)] = value if isinstance(value, str) else str(value)
    return predictions


def save_predictions(path: str, predictions: dict[str, str]) -> None:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(predictions, handle, indent=2)


def run_resume_loop(
    items: list[Item],
    prediction_file: str,
    generate: Generate,
    *,
    start_message: str | None = None,
) -> None:
    """Skip ids already in the prediction file and write the file after each new row."""
    predictions = load_predictions(prediction_file)
    if start_message:
        print(start_message)
    processed = 0
    total = len(items)
    for index, item in enumerate(items):
        question = item.get("question")
        item_id = item.get("id")
        if not question or not item_id or item_id in predictions:
            continue
        predictions[str(item_id)] = generate(item)
        processed += 1
        print(f"Processed {processed} (Total: {index + 1}/{total}) (ID: {item_id})")
        save_predictions(prediction_file, predictions)
    print(f"Benchmark finished. Predictions saved to {prediction_file}")


def complete_prompt(
    server_url: str,
    prompt: str,
    *,
    template: str,
    temperature: float,
    max_tokens: int,
    failure: str,
) -> str:
    payload = build_completion_payload(
        prompt,
        template=template,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    try:
        response = requests.post(server_url, json=payload, timeout=120)
        response.raise_for_status()
        return str(response.json()["content"]).strip()
    except requests.exceptions.RequestException as exc:
        print(f"Error communicating with server: {exc}")
        return failure


def complete_from_args(
    args: argparse.Namespace,
    prompt: str,
    template: str,
    max_tokens: int,
    failure: str,
) -> str:
    return complete_prompt(
        args.server_url,
        prompt,
        template=template,
        temperature=args.temperature,
        max_tokens=max_tokens,
        failure=failure,
    )


def render_pruned_prompt(
    template: str,
    full_schema: str,
    question: str,
    *,
    examples: str = "",
) -> str:
    pruned = get_pruned_schema(full_schema, question)
    important_tables = f"-- IMPORTANT TABLES:\n{pruned}\n\n-- FULL SCHEMA:" if pruned else "-- FULL SCHEMA:"
    return str(
        render_prompt(
            template,
            question=question,
            important_tables=important_tables,
            full_schema=full_schema,
            examples=examples,
        )
    )
