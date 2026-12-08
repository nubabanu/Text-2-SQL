# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import sys
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from prompts import render_prompt
from resume import complete_prompt, load_schema_and_benchmark, parsed_benchmark_args, run_resume_loop

SCHEMA_PATH = "./evaluation_data/mimic_iv.sql"
BENCHMARK_FILE_PATH = "./evaluation_data/annotated.json"
PREDICTION_FILE_PATH = "./input/res/prediction.json"
MAX_TOKENS = 2048

PROMPT_TEMPLATE = """### Instruction:
You are a SQL expert. Given a database schema and a question, your job is to write a syntactically correct SQL query.

### Schema:
{schema}

### Question:
{question}

### SQL:
"""


def run_inference_server(
    question: str,
    schema: str,
    *,
    template: str = PROMPT_TEMPLATE,
    server_url: str = "http://localhost:8081/completion",
    temperature: float = 0.0,
) -> str:
    full_prompt = render_prompt(template, question=question, schema=schema)
    failure = f"ERROR: Failed to get response from server for question: {question}"
    return str(
        complete_prompt(
            server_url,
            full_prompt,
            template=template,
            temperature=temperature,
            max_tokens=MAX_TOKENS,
            failure=failure,
        )
    )


def main() -> None:
    args, template, prediction_file = parsed_benchmark_args(PREDICTION_FILE_PATH, PROMPT_TEMPLATE)
    loaded = load_schema_and_benchmark(SCHEMA_PATH, BENCHMARK_FILE_PATH)
    if loaded is None:
        return
    schema_sql, benchmark_data = loaded

    def generate(item: dict[str, Any]) -> str:
        return run_inference_server(
            str(item["question"]),
            schema_sql,
            template=template,
            server_url=args.server_url,
            temperature=args.temperature,
        )

    run_resume_loop(benchmark_data, prediction_file, generate, start_message="Starting benchmark...")


if __name__ == "__main__":
    main()
