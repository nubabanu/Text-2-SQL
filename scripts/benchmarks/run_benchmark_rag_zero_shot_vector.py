# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import sys
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from prompts import render_prompt
from rag_components_vector_based import select_vector_schema
from resume import (
    SERVER_FAILURE,
    complete_from_args,
    load_schema_and_benchmark,
    parsed_benchmark_args,
    run_resume_loop,
)

SCHEMA_PATH = "./evaluation_data/mimic_iv.sql"
BENCHMARK_FILE_PATH = "./evaluation_data/annotated.json"
PREDICTION_FILE_PATH = "./input/res/prediction_rag_zero_shot_vector.json"
MAX_TOKENS = 2048

PROMPT_TEMPLATE = """### Instruction:
You are a SQL expert. Given a database schema and a question, your job is to write a syntactically correct SQL query.

### Database Schema:
{schema}

### Question:
{question}

### SQL:
"""


def main() -> None:
    args, template, prediction_file = parsed_benchmark_args(PREDICTION_FILE_PATH, PROMPT_TEMPLATE)
    loaded = load_schema_and_benchmark(SCHEMA_PATH, BENCHMARK_FILE_PATH)
    if loaded is None:
        raise SystemExit(1)
    full_schema, benchmark_data = loaded

    def generate(item: dict[str, Any]) -> str:
        question = str(item["question"])
        prompt = render_prompt(
            template, question=question, schema=select_vector_schema(full_schema, question)
        )
        return str(complete_from_args(args, prompt, template, MAX_TOKENS, SERVER_FAILURE))

    run_resume_loop(benchmark_data, prediction_file, generate)


if __name__ == "__main__":
    main()
