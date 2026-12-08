# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json
import os
from pathlib import Path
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
from rag_components_vector_based import get_pruned_schema_vector
from run_benchmark_rag_few_shot_similar import (
    encode_examples,
    format_few_shot_examples,
    get_similar_examples,
    load_few_shot_examples,
)

SCHEMA_PATH = "./evaluation_data/mimic_iv.sql"
BENCHMARK_FILE_PATH = "./evaluation_data/annotated.json"
PREDICTION_FILE_PATH = "./input/res/prediction_rag_few_shot_similar_vector.json"
SERVER_URL = "http://localhost:8081/completion"
MAX_TOKENS = 2048

TRAINING_DATA_PATH = "./train_data/annotated.json"
NUM_FEW_SHOT_EXAMPLES = 3

SCHEMA_TOP_K = 5
SCHEMA_THRESHOLD = 0.3
INCLUDE_RELATED_TABLES = True

PROMPT_TEMPLATE = """### Instruction:
You are a SQL expert. Given a database schema and a question, your job is to write a syntactically correct SQL query. Below are some examples.

### Database Schema:
{schema}

{few_shot_examples}
### Question:
{question}

### SQL:
"""


def select_vector_schema(full_schema: str, question: str) -> str:
    pruned_schema = get_pruned_schema_vector(
        full_schema,
        question,
        top_k=SCHEMA_TOP_K,
        threshold=SCHEMA_THRESHOLD,
        include_related=INCLUDE_RELATED_TABLES,
    )
    return pruned_schema if pruned_schema else full_schema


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

    all_few_shot_examples = load_few_shot_examples(TRAINING_DATA_PATH)
    example_embeddings = encode_examples(all_few_shot_examples)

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

    processed_count = 0
    for idx, item in enumerate(benchmark_data):
        question = item.get("question")
        item_id = item.get("id")
        if not question or not item_id or item_id in predictions_dict:
            continue

        similar_examples = get_similar_examples(
            question,
            all_few_shot_examples,
            NUM_FEW_SHOT_EXAMPLES,
            example_embeddings=example_embeddings,
        )
        few_shot_examples_str = format_few_shot_examples(similar_examples)
        selected_schema = select_vector_schema(full_schema, question)
        full_prompt = render_prompt(
            template,
            question=question,
            schema=selected_schema,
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
