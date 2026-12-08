# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import sys
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from prompts import render_prompt
from rag_components import get_dynamic_schema, get_few_shot_examples
from resume import complete_prompt, load_benchmark_items, parsed_benchmark_args, run_resume_loop

DB_PATH = "./evaluation_data/mimic_iv.sqlite"
FEW_SHOT_EXAMPLES_PATH = "./evaluation_data/few_shot_examples.json"
BENCHMARK_FILE_PATH = "./evaluation_data/annotated.json"
PREDICTION_FILE_PATH = "./input/res/prediction.json"
MAX_TOKENS = 2048

PROMPT_TEMPLATE = """### Instruction:
You are a SQL expert. Given a database schema and a question, your job is to write a syntactically correct SQL query.

### Database Schema:
{schema}

### Examples:
{examples}

### Question:
{question}

### SQL:
"""


def run_inference_with_rag(
    question: str,
    schema: str,
    examples: str,
    *,
    template: str = PROMPT_TEMPLATE,
    server_url: str = "http://localhost:8081/completion",
    temperature: float = 0.0,
) -> str:
    full_prompt = render_prompt(template, question=question, schema=schema, examples=examples)
    return str(
        complete_prompt(
            server_url,
            full_prompt,
            template=template,
            temperature=temperature,
            max_tokens=MAX_TOKENS,
            failure=f"ERROR: Failed to get response from server for question: {question}",
        )
    )


def main() -> None:
    args, template, prediction_file = parsed_benchmark_args(PREDICTION_FILE_PATH, PROMPT_TEMPLATE)
    schema_context = get_dynamic_schema(DB_PATH)
    few_shot_examples = get_few_shot_examples(FEW_SHOT_EXAMPLES_PATH)
    if not schema_context:
        print("Could not build schema context. Aborting benchmark.")
        return
    benchmark_data = load_benchmark_items(BENCHMARK_FILE_PATH)
    if benchmark_data is None:
        return

    def generate(item: dict[str, Any]) -> str:
        return run_inference_with_rag(
            str(item["question"]),
            schema_context,
            few_shot_examples,
            template=template,
            server_url=args.server_url,
            temperature=args.temperature,
        )

    run_resume_loop(
        benchmark_data,
        prediction_file,
        generate,
        start_message="\nStarting RAG benchmark...",
    )


if __name__ == "__main__":
    main()
