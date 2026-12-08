# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import argparse
from typing import Any

PROMPTS: dict[str, str] = {
    "baseline": """### Instruction:
You are a SQL expert. Given a database schema and a question,
your job is to write a syntactically correct SQL query.

### Schema:
{schema}

### Question:
{question}

### SQL:
""",
    "chain_of_thought": """### Instruction:
You are a SQL expert. Given a database schema and a question,
think step-by-step before writing the SQL query.

Step 1: Identify which tables are relevant
Step 2: Identify the required columns
Step 3: Determine any joins needed
Step 4: Write the SQL query

### Schema:
{schema}

### Question:
{question}

### Step 1 - Relevant tables:
""",
    "instruction_driven": """You are an expert SQL translator.
Follow these rules:
1. Always use DISTINCT when counting different items
2. Use JOINs to combine tables with matching IDs
3. Use GROUP BY for aggregations
4. Enclose table/column names in backticks if they contain spaces
5. Use appropriate WHERE clauses to filter data
6. Order results when it makes sense for the question

Given the schema and question below, write only the SQL query:

### Schema:
{schema}

### Question:
{question}

### SQL:
""",
    "schema_explanation": """### Instruction:
You are a SQL expert. Given a database schema with explanations and a question,
write a syntactically correct SQL query.

### Schema Explanation:
The database contains medical records with the following structure:
- Patient information tables (demographics, admissions)
- Clinical data tables (diagnoses, procedures, prescriptions)
- Laboratory and measurement tables
- Reference tables for codes and descriptions

### Schema:
{schema}

### Question:
{question}

### SQL:
""",
    "minimal": """Database schema:
{schema}

Question: {question}

SQL query:
""",
    "role_enhanced": """### Instruction:
You are an expert database analyst specializing in healthcare data.
Your task is to translate natural language questions into precise SQL queries.

### Database Schema:
{schema}

### Question:
{question}

### Instructions:
- Write a syntactically correct SQL query
- Ensure proper JOIN conditions
- Use appropriate WHERE clauses
- Consider GROUP BY for aggregations
- Use DISTINCT when counting unique items

### SQL:
""",
    "detailed_cot": """### Instruction:
You are a SQL expert. Analyze the question carefully and construct the query step by step.

### Schema:
{schema}

### Question:
{question}

### Analysis:
First, let me identify:
1. What is being asked?
2. Which tables contain the needed information?
3. What columns are required?
4. What joins are needed to connect the tables?
5. What filters or conditions should be applied?
6. What aggregations or groupings are needed?

Based on this analysis, the SQL query is:

### SQL:
""",
}

SQL_PROMPT_SUFFIXES = ("### SQL:", "SQL query:")


def resolve_template(variant: str, default_template: str) -> str:
    if variant == "default":
        return default_template
    if variant not in PROMPTS:
        valid = ", ".join(["default", *PROMPTS.keys()])
        raise ValueError(f"Unknown prompt variant '{variant}'. Expected one of: {valid}")
    return PROMPTS[variant]


def stop_tokens_for(template: str) -> list[str]:
    stripped = template.rstrip()
    if stripped.endswith(SQL_PROMPT_SUFFIXES):
        return ["###", "<|im_end|>", "<|endoftext|>"]
    return ["### Instruction:", "### Question:", "### Database Schema:", "<|im_end|>", "<|endoftext|>"]


def render_prompt(
    template: str,
    *,
    question: str,
    schema: str = "",
    important_tables: str = "",
    full_schema: str = "",
    examples: str = "",
) -> str:
    combined_schema = schema
    if not combined_schema:
        combined_schema = f"{important_tables}\n{full_schema}".strip() if important_tables else full_schema

    examples_clean = examples.strip()
    if examples_clean and "{examples}" not in template and "{few_shot_examples}" not in template:
        combined_schema = f"{combined_schema}\n\n### Examples:\n{examples_clean}".strip()

    return template.format(
        schema=combined_schema,
        important_tables=important_tables,
        full_schema=full_schema,
        examples=examples_clean,
        few_shot_examples=examples_clean,
        question=question,
    )


def build_completion_payload(
    prompt: str,
    *,
    template: str,
    max_tokens: int = 2048,
    temperature: float = 0.0,
) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temperature,
        "stop": stop_tokens_for(template),
    }


def build_benchmark_parser(default_prediction_path: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run EHRSQL benchmark inference against llama-server.")
    parser.add_argument(
        "--prompt-variant",
        default="default",
        choices=["default", *PROMPTS.keys()],
        help="Named prompt variant (or 'default' for the strategy template).",
    )
    parser.add_argument(
        "--prediction-file",
        default=default_prediction_path,
        help="Path to write incremental predictions JSON.",
    )
    parser.add_argument(
        "--server-url",
        default="http://localhost:8081/completion",
        help="llama-server completion endpoint URL.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 for deterministic decoding).",
    )
    return parser
