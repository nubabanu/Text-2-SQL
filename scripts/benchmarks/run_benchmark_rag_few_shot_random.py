# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json
import os
from pathlib import Path
import random
import sys

import requests

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from prompts import (
    build_benchmark_parser,
    build_completion_payload,
    render_prompt,
    resolve_template,
)
from rag_components_with_schema_pruning import get_pruned_schema

SCHEMA_PATH = "./evaluation_data/mimic_iv.sql"
BENCHMARK_FILE_PATH = "./evaluation_data/annotated.json"
PREDICTION_FILE_PATH = "./input/res/prediction_rag_few_shot_random.json"
SERVER_URL = "http://localhost:8081/completion"
MAX_TOKENS = 2048

FEW_SHOT_EXAMPLES_PATH = "./evaluation_data/few_shot_examples.json"
NUM_FEW_SHOT_EXAMPLES = 3

PROMPT_TEMPLATE = """### Instruction:
You are a SQL expert. Given a database schema and a question, your job is to write a syntactically correct SQL query. Below are some examples.

### Database Schema:
{important_tables}
{full_schema}

{few_shot_examples}
### Question:
{question}

### SQL:
"""


def load_and_format_few_shot_examples(file_path: str, num_examples: int) -> str:
    try:
        with open(file_path, encoding="utf-8") as handle:
            examples = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(
            f"Warning: Could not load few-shot examples from {file_path}. Proceeding without them. Error: {exc}"
        )
        return ""

    selected_examples = examples if len(examples) < num_examples else random.sample(examples, num_examples)
    formatted_examples = [
        f"### Question:\n{example['question']}\n\n### SQL:\n{example['query']}"
        for example in selected_examples
        if example.get("question") and example.get("query")
    ]
    return "\n\n".join(formatted_examples)


def run_inference_with_rag(
    full_prompt: str,
    *,
    template: str = PROMPT_TEMPLATE,
    server_url: str = SERVER_URL,
    temperature: float = 0.0,
) -> str:
    payload = build_completion_payload(
        full_prompt,
        template=template,
        max_tokens=MAX_TOKENS,
        temperature=temperature,
    )
    try:
        response = requests.post(server_url, json=payload, timeout=120)
        response.raise_for_status()
        return str(response.json()["content"]).strip()
    except requests.exceptions.RequestException as exc:
        print(f"Error communicating with server: {exc}")
        return "ERROR: Failed to get response from server."


def main() -> None:
    if hasattr(sys.stdout, "reconfigure") and sys.stdout.encoding != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    parser = build_benchmark_parser(PREDICTION_FILE_PATH)
    args = parser.parse_args()
    template = resolve_template(args.prompt_variant, PROMPT_TEMPLATE)
    prediction_file = args.prediction_file

    few_shot_examples_str = load_and_format_few_shot_examples(FEW_SHOT_EXAMPLES_PATH, NUM_FEW_SHOT_EXAMPLES)

    try:
        with open(SCHEMA_PATH, encoding="utf-8") as handle:
            full_schema = handle.read()
    except FileNotFoundError:
        print(f"Error: Schema file not found at '{SCHEMA_PATH}'")
        raise SystemExit(1) from None
    try:
        with open(BENCHMARK_FILE_PATH, encoding="utf-8") as handle:
            benchmark_data = json.load(handle)
    except FileNotFoundError:
        print(f"Error: Benchmark file not found at '{BENCHMARK_FILE_PATH}'")
        raise SystemExit(1) from None

    predictions_dict: dict[str, str] = {}
    if os.path.exists(prediction_file):
        print(f"Resuming from existing prediction file: {prediction_file}")
        try:
            with open(prediction_file, encoding="utf-8") as handle:
                predictions_dict = json.load(handle)
        except (json.JSONDecodeError, FileNotFoundError):
            predictions_dict = {}

    print(f"\nStarting RAG benchmark with {NUM_FEW_SHOT_EXAMPLES} random few-shot examples...")
    processed_count = 0
    for idx, item in enumerate(benchmark_data):
        question = item.get("question")
        item_id = item.get("id")
        if not question or not item_id or item_id in predictions_dict:
            continue

        pruned_schema = get_pruned_schema(full_schema, question)
        important_tables = (
            f"-- IMPORTANT TABLES:\n{pruned_schema}\n\n-- FULL SCHEMA:"
            if pruned_schema
            else "-- FULL SCHEMA:"
        )
        full_prompt = render_prompt(
            template,
            question=question,
            important_tables=important_tables,
            full_schema=full_schema,
            examples=few_shot_examples_str,
        )

        generated_sql = run_inference_with_rag(
            full_prompt,
            template=template,
            server_url=args.server_url,
            temperature=args.temperature,
        )
        predictions_dict[item_id] = generated_sql
        processed_count += 1
        print(f"Processed {processed_count} (Total: {idx + 1}/{len(benchmark_data)}) (ID: {item_id})")

        out_dir = os.path.dirname(prediction_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(prediction_file, "w", encoding="utf-8") as handle:
            json.dump(predictions_dict, handle, indent=2)

    print(f"Benchmark finished. Predictions saved to {prediction_file}")


if __name__ == "__main__":
    main()
