import json
import sqlite3
import os

def validate_ground_truth_queries():
    
    db_path = r"C:\Uni\Bachelorarbeit\bachelor_thesis_project\evaluation_data\mimic_iv.sqlite"
    ground_truth_file = r"C:\Uni\Bachelorarbeit\bachelor_thesis_project\evaluation_data\annotated.json"

    if not os.path.exists(db_path):
        print(f"ERROR: Database file not found at '{db_path}'")
        return
    if not os.path.exists(ground_truth_file):
        print(f"ERROR: Ground truth file not found at '{ground_truth_file}'")
        return

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    with open(ground_truth_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    total_queries = 0
    successful_queries = 0
    failed_queries = []

    for i, item in enumerate(data):
        query_id = item.get("id")
        query_sql = item.get("query")

        if not query_id or not query_sql:
            continue

        if query_sql == 'null':
            continue

        total_queries += 1

        try:

            cursor.execute(query_sql)
            successful_queries += 1
            print('.', end='', flush=True)

        except sqlite3.Error as e:
            failed_queries.append({
                "id": query_id,
                "query": query_sql,
                "error": str(e)
            })
            print('F', end='', flush=True)
        
        if (i + 1) % 100 == 0:
            print(f"  ({i+1}/{len(data)})")


    if failed_queries:
        for failure in failed_queries:
            print(f"ID: {failure['id']}")
            print(f"  Query: {failure['query']}")
            print(f"  Error: {failure['error']}\n")
    

    conn.close()

if __name__ == "__main__":
    validate_ground_truth_queries()
