# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json
import sys
from pathlib import Path
from collections.abc import Callable
from typing import Any

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag_components_vector_based import get_embedding_model
from resume import (
    PRUNED_FEW_SHOT_TEMPLATE,
    SERVER_FAILURE,
    complete_from_args,
    load_schema_and_benchmark,
    parsed_benchmark_args,
    render_pruned_prompt,
    run_resume_loop,
)

SCHEMA_PATH = "./evaluation_data/mimic_iv.sql"
BENCHMARK_FILE_PATH = "./evaluation_data/annotated.json"
PREDICTION_FILE_PATH = "./input/res/prediction_rag_few_shot_similar.json"
MAX_TOKENS = 2048

TRAINING_DATA_PATH = "./train_data/annotated.json"
NUM_FEW_SHOT_EXAMPLES = 3
PROMPT_TEMPLATE = PRUNED_FEW_SHOT_TEMPLATE


def load_few_shot_examples(file_path: str) -> list[dict[str, Any]]:
    try:
        with open(file_path, encoding="utf-8") as handle:
            return list(json.load(handle))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Warning: Could not load few-shot examples from {file_path}. Error: {exc}")
        return []


def encode_examples(examples: list[dict[str, Any]], model: Any | None = None) -> np.ndarray | None:
    if not examples:
        return None
    encoder = model if model is not None else get_embedding_model()
    questions = [ex.get("question", "") for ex in examples]
    vectors = np.asarray(encoder.encode(questions, convert_to_numpy=True), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized: np.ndarray = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    return normalized


def get_similar_examples(
    question: str,
    examples: list[dict[str, Any]],
    num_examples: int,
    *,
    example_embeddings: np.ndarray | None = None,
    model: Any | None = None,
) -> list[dict[str, Any]]:
    if not examples or num_examples <= 0:
        return []

    encoder = model if model is not None else get_embedding_model()
    matrix = (
        example_embeddings if example_embeddings is not None else encode_examples(examples, model=encoder)
    )
    if matrix is None:
        return []

    q_vec = np.asarray(encoder.encode(question, convert_to_numpy=True), dtype=np.float32)
    q_norm = float(np.linalg.norm(q_vec))
    if q_norm > 0:
        q_vec = q_vec / q_norm

    similarities = matrix @ q_vec
    top_indices = np.argsort(similarities)[-num_examples:][::-1]
    return [examples[int(i)] for i in top_indices]


def similar_examples_text(
    question: str,
    examples: list[dict[str, Any]],
    num_examples: int,
    example_embeddings: np.ndarray | None,
) -> str:
    chosen = get_similar_examples(
        question,
        examples,
        num_examples,
        example_embeddings=example_embeddings,
    )
    return format_few_shot_examples(chosen)


def open_similar_benchmark(
    default_prediction: str,
    template: str,
    schema_path: str,
    benchmark_path: str,
    training_path: str,
) -> tuple[Any, str, str, list[dict[str, Any]], np.ndarray | None, str, list[dict[str, Any]]]:
    args, resolved, prediction_file = parsed_benchmark_args(default_prediction, template)
    examples = load_few_shot_examples(training_path)
    embeddings = encode_examples(examples)
    loaded = load_schema_and_benchmark(schema_path, benchmark_path)
    if loaded is None:
        raise SystemExit(1)
    schema, items = loaded
    return args, resolved, prediction_file, examples, embeddings, schema, items


def run_similar_benchmark(
    default_prediction: str,
    template: str,
    schema_path: str,
    benchmark_path: str,
    training_path: str,
    *,
    build_prompt: Callable[[str, str, str, str], str],
    max_tokens: int,
    start_message: str | None = None,
) -> None:
    prepared = open_similar_benchmark(
        default_prediction, template, schema_path, benchmark_path, training_path
    )
    args, resolved, prediction_file, examples, embeddings, schema, items = prepared

    def generate(item: dict[str, Any]) -> str:
        question = str(item["question"])
        text = similar_examples_text(question, examples, NUM_FEW_SHOT_EXAMPLES, embeddings)
        prompt = build_prompt(resolved, schema, question, text)
        return str(complete_from_args(args, prompt, resolved, max_tokens, SERVER_FAILURE))

    run_resume_loop(items, prediction_file, generate, start_message=start_message)


def format_few_shot_examples(selected_examples: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"### Question:\n{ex['question']}\n\n### SQL:\n{ex['query']}"
        for ex in selected_examples
        if ex.get("question") and ex.get("query")
    )


def main() -> None:
    def build_prompt(template: str, schema: str, question: str, examples: str) -> str:
        return str(render_pruned_prompt(template, schema, question, examples=examples))

    run_similar_benchmark(
        PREDICTION_FILE_PATH,
        PROMPT_TEMPLATE,
        SCHEMA_PATH,
        BENCHMARK_FILE_PATH,
        TRAINING_DATA_PATH,
        build_prompt=build_prompt,
        max_tokens=MAX_TOKENS,
        start_message=f"\nStarting RAG benchmark with {NUM_FEW_SHOT_EXAMPLES} similar few-shot examples...",
    )


if __name__ == "__main__":
    main()
