import os
import json
import requests
import sys
import random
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
        with open(file_path, 'r', encoding='utf-8') as f:
            examples = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Warning: Could not load few-shot examples from {file_path}. Proceeding without them. Error: {e}")
        return ""

    if len(examples) < num_examples:
        print(f"Warning: Not enough examples in {file_path} to meet the required number of {num_examples}. Using all {len(examples)} available examples.")
        selected_examples = examples
    else:
        selected_examples = random.sample(examples, num_examples)

    formatted_examples = []
    for example in selected_examples:
        question = example.get("question")
        sql = example.get("query")
        if question and sql:
            formatted_examples.append(f"### Question:\n{question}\n\n### SQL:\n{sql}")

    return "\\n\\n".join(formatted_examples)

def run_inference_with_rag(full_prompt: str) -> str:
    headers = {"Content-Type": "application/json"}
    data = {
        "prompt": full_prompt,
        "n_predict": MAX_TOKENS,
        "stop": ["###"]
    }
    try:
        response = requests.post(SERVER_URL, headers=headers, json=data)
        response.raise_for_status()
        generated_sql = response.json()['content']
        return generated_sql.strip()
    except requests.exceptions.RequestException as e:
        print(f"Error communicating with server: {e}")
        return "ERROR: Failed to get response from server."

def main():
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')

    few_shot_examples_str = load_and_format_few_shot_examples(FEW_SHOT_EXAMPLES_PATH, NUM_FEW_SHOT_EXAMPLES)

    try:
        with open(SCHEMA_PATH, "r", encoding='utf-8') as f:
            full_schema = f.read()
    except FileNotFoundError:
        print(f"Error: Schema file not found at '{SCHEMA_PATH}'")
        exit(1)
    try:
        with open(BENCHMARK_FILE_PATH, "r", encoding='utf-8') as f:
            benchmark_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Benchmark file not found at '{BENCHMARK_FILE_PATH}'")
        exit(1)

    predictions_dict = {}
    if os.path.exists(PREDICTION_FILE_PATH):
        print(f"Resuming from existing prediction file: {PREDICTION_FILE_PATH}")
        try:
            with open(PREDICTION_FILE_PATH, "r", encoding='utf-8') as f:
                predictions_dict = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            predictions_dict = {}

    print(f"\\nStarting RAG benchmark with {NUM_FEW_SHOT_EXAMPLES} random few-shot examples...")

    processed_count = 0
    for i, item in enumerate(benchmark_data):
        question = item.get("question")
        item_id = item.get("id")
        
        if not question or not item_id:
            continue
        if item_id in predictions_dict:
            continue

        pruned_schema = get_pruned_schema(full_schema, question)
        important_tables = f"-- IMPORTANT TABLES:\\n{pruned_schema}\\n\\n-- FULL SCHEMA:" if pruned_schema else "-- FULL SCHEMA:"

        full_prompt = PROMPT_TEMPLATE.format(
            important_tables=important_tables,
            full_schema=full_schema,
            few_shot_examples=few_shot_examples_str,
            question=question
        )

        generated_sql = run_inference_with_rag(full_prompt)
        predictions_dict[item_id] = generated_sql

        processed_count += 1
        print(f"--- Processed {processed_count} (Total: {i+1}/{len(benchmark_data)}) (ID: {item_id}) ---")
        printable_sql = generated_sql.encode('utf-8', 'replace').decode('utf-8')
        print(f"Generated SQL: {printable_sql}\\n")

        os.makedirs(os.path.dirname(PREDICTION_FILE_PATH), exist_ok=True)
        with open(PREDICTION_FILE_PATH, "w", encoding='utf-8') as f:
            json.dump(predictions_dict, f, indent=2)

    print(f"Benchmark finished. Predictions saved to {PREDICTION_FILE_PATH}")

if __name__ == "__main__":
    main()
