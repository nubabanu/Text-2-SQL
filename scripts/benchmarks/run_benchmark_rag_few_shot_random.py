# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json
import random
import sys
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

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
PREDICTION_FILE_PATH = "./input/res/prediction_rag_few_shot_random.json"
MAX_TOKENS = 2048

FEW_SHOT_EXAMPLES_PATH = "./evaluation_data/few_shot_examples.json"
NUM_FEW_SHOT_EXAMPLES = 3
PROMPT_TEMPLATE = PRUNED_FEW_SHOT_TEMPLATE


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


def main() -> None:
    args, template, prediction_file = parsed_benchmark_args(PREDICTION_FILE_PATH, PROMPT_TEMPLATE)
    few_shot_examples_str = load_and_format_few_shot_examples(FEW_SHOT_EXAMPLES_PATH, NUM_FEW_SHOT_EXAMPLES)
    loaded = load_schema_and_benchmark(SCHEMA_PATH, BENCHMARK_FILE_PATH)
    if loaded is None:
        raise SystemExit(1)
    full_schema, benchmark_data = loaded

    def generate(item: dict[str, Any]) -> str:
        question = str(item["question"])
        prompt = render_pruned_prompt(template, full_schema, question, examples=few_shot_examples_str)
        return str(complete_from_args(args, prompt, template, MAX_TOKENS, SERVER_FAILURE))

    run_resume_loop(
        benchmark_data,
        prediction_file,
        generate,
        start_message=f"\nStarting RAG benchmark with {NUM_FEW_SHOT_EXAMPLES} random few-shot examples...",
    )


if __name__ == "__main__":
    main()
