import json
import re
import os

def extract_sql_cleverly(raw_text: str) -> str:
    
    match = re.search(r"```sql\s*(.*?)\s*```", raw_text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    match = re.search(r"```\s*(.*?)\s*```", raw_text, re.DOTALL)
    if match:
        potential_sql = match.group(1).strip()
        if potential_sql.lower().lstrip().startswith('select'):
             return potential_sql

    
    last_select_pos = raw_text.lower().rfind('select')
    if last_select_pos != -1:
        potential_sql = raw_text[last_select_pos:]
        
        potential_sql = potential_sql.split('```')[0]
        
        return potential_sql.strip()

    return ""

def main():
    
    original_file_path = "input/res/prediction.json"

    output_directory = "evaluation_data"
    cleaned_file_path = os.path.join(output_directory, "prediction_cleaned.json")

    print(f"Loading original predictions from: {original_file_path}")

    try:
        with open(original_file_path, 'r', encoding='utf-8') as f:
            predictions = json.load(f)
    except FileNotFoundError:
        print(f"ERROR: The file was not found at {original_file_path}")
        return
    except json.JSONDecodeError:
        print(f"ERROR: The file at {original_file_path} is not a valid JSON file.")
        return

    cleaned_predictions = {}
    queries_recovered = 0
    
    simple_cleaned_path = r"C:\Uni\Bachelorarbeit\bachelor_thesis_project\evaluation_data\prediction_cleaned.json"
    simple_cleaned_data = {}
    if os.path.exists(simple_cleaned_path):
        with open(simple_cleaned_path, 'r', encoding='utf-8') as f:
            simple_cleaned_data = json.load(f)

    for question_id, generated_text in predictions.items():
        cleaned_sql = extract_sql_cleverly(generated_text)
        cleaned_predictions[question_id] = cleaned_sql

        previous_result = simple_cleaned_data.get(question_id, "")
        if not previous_result and cleaned_sql:
            queries_recovered += 1
            print(f"[+] Recovered query for ID: {question_id}")

    os.makedirs(output_directory, exist_ok=True)
    
    with open(cleaned_file_path, 'w', encoding='utf-8') as f:
        json.dump(cleaned_predictions, f, indent=4)


if __name__ == "__main__":
    main()
