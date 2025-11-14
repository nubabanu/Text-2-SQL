import os
import json
import requests
import sys
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from rag_components_vector_based import get_pruned_schema_vector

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
{important_tables}
{full_schema}

{few_shot_examples}
### Question:
{question}

### SQL:
"""

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')  
print("Model loaded successfully.")

def load_few_shot_examples(file_path: str):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            examples = json.load(f)
        return examples
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Warning: Could not load few-shot examples from {file_path}. Error: {e}")
        return []

def get_similar_examples(question: str, examples: list, num_examples: int) -> list:
    if not examples:
        return []
    
    example_questions = [ex.get("question", "") for ex in examples]
    
    question_embedding = embedding_model.encode([question])
    example_embeddings = embedding_model.encode(example_questions)
    
    similarities = cosine_similarity(question_embedding, example_embeddings)[0]
    
    top_indices = np.argsort(similarities)[-num_examples:][::-1]
    
    return [examples[i] for i in top_indices]

def format_few_shot_examples(selected_examples: list) -> str:
    formatted_examples = []
    for example in selected_examples:
        question = example.get("question")
        sql = example.get("query")
        if question and sql:
            formatted_examples.append(f"### Question:\n{question}\n\n### SQL:\n{sql}")
    
    return "\n\n".join(formatted_examples)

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

    all_few_shot_examples = load_few_shot_examples(TRAINING_DATA_PATH)
    if not all_few_shot_examples:
        print("Warning: No few-shot examples available. Proceeding without them.")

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

    processed_count = 0
    for i, item in enumerate(benchmark_data):
        question = item.get("question")
        item_id = item.get("id")
        
        if not question or not item_id:
            continue
        if item_id in predictions_dict:
            continue

        similar_examples = get_similar_examples(question, all_few_shot_examples, NUM_FEW_SHOT_EXAMPLES)
        few_shot_examples_str = format_few_shot_examples(similar_examples)

        pruned_schema = get_pruned_schema_vector(
            full_schema, 
            question, 
            top_k=SCHEMA_TOP_K, 
            threshold=SCHEMA_THRESHOLD,
            include_related=INCLUDE_RELATED_TABLES
        )
        
        important_tables = f"-- IMPORTANT TABLES:\n{pruned_schema}\n\n-- FULL SCHEMA:" if pruned_schema else "-- FULL SCHEMA:"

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
        print(f"Generated SQL: {printable_sql}\n")

        os.makedirs(os.path.dirname(PREDICTION_FILE_PATH), exist_ok=True)
        with open(PREDICTION_FILE_PATH, "w", encoding='utf-8') as f:
            json.dump(predictions_dict, f, indent=2)

    print(f"Benchmark finished. Predictions saved to {PREDICTION_FILE_PATH}")

if __name__ == "__main__":
    main()
