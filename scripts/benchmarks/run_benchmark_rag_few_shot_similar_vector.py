# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from prompts import render_prompt
from rag_components_vector_based import select_vector_schema
from run_benchmark_rag_few_shot_similar import run_similar_benchmark

SCHEMA_PATH = "./evaluation_data/mimic_iv.sql"
BENCHMARK_FILE_PATH = "./evaluation_data/annotated.json"
PREDICTION_FILE_PATH = "./input/res/prediction_rag_few_shot_similar_vector.json"
MAX_TOKENS = 2048

TRAINING_DATA_PATH = "./train_data/annotated.json"
NUM_FEW_SHOT_EXAMPLES = 3

PROMPT_TEMPLATE = """### Instruction:
You are a SQL expert. Given a database schema and a question, your job is to write a syntactically correct SQL query. Below are some examples.

### Database Schema:
{schema}

{few_shot_examples}
### Question:
{question}

### SQL:
"""


def main() -> None:
    def build_prompt(template: str, schema: str, question: str, examples: str) -> str:
        selected = select_vector_schema(schema, question)
        return str(render_prompt(template, question=question, schema=selected, examples=examples))

    run_similar_benchmark(
        PREDICTION_FILE_PATH,
        PROMPT_TEMPLATE,
        SCHEMA_PATH,
        BENCHMARK_FILE_PATH,
        TRAINING_DATA_PATH,
        build_prompt=build_prompt,
        max_tokens=MAX_TOKENS,
    )


if __name__ == "__main__":
    main()
