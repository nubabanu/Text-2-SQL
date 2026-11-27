#!/bin/bash
set -e

PROJECT_DIR="/app/home/sicim/bachelor_thesis_project"
MODELS_DIR="$PROJECT_DIR/models"
LLAMA_CPP_PATH="$PROJECT_DIR/external/llama.cpp"
TEXT_TO_SQL_DIR="$PROJECT_DIR/text-to-sql"
RESULTS_BASE_DIR="$PROJECT_DIR/text-to-sql/evaluation_results"
DB_PATH="$PROJECT_DIR/evaluation_data/mimic_iv.sqlite"
DATA_FILE="$PROJECT_DIR/evaluation_data/annotated.json"
FT_ENV_ACTIVATE_PATH="$PROJECT_DIR/ft-env/bin/activate"
CONDA_BASE_PATH="/app/home/sicim/miniconda3"
EVAL_ENV_NAME="ehrsql_eval"
SERVER_HOST="127.0.0.1"
SERVER_PORT=8081
GPU_LAYERS=999

PROMPT_VARIANTS=(
    "baseline"
    "chain_of_thought"
    "instruction_driven"
    "schema_explanation"
    "minimal"
    "role_enhanced"
    "detailed_cot"
)

declare -A PROMPTS
PROMPTS["baseline"]='PROMPT_TEMPLATE = """### Instruction:
You are a SQL expert. Given a database schema and a question, 
your job is to write a syntactically correct SQL query.

### Schema:
{schema}

### Question:
{question}

### SQL:
"""'

PROMPTS["chain_of_thought"]='PROMPT_TEMPLATE = """### Instruction:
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
"""'

PROMPTS["instruction_driven"]='PROMPT_TEMPLATE = """You are an expert SQL translator. 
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
"""'

PROMPTS["schema_explanation"]='PROMPT_TEMPLATE = """### Instruction:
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
"""'

PROMPTS["minimal"]='PROMPT_TEMPLATE = """Database schema:
{schema}

Question: {question}

SQL query:
"""'

PROMPTS["role_enhanced"]='PROMPT_TEMPLATE = """### Instruction:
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
"""'

PROMPTS["detailed_cot"]='PROMPT_TEMPLATE = """### Instruction:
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
"""'

cleanup_server() {
    if [ ! -z "$SERVER_PID" ]; then
        kill $SERVER_PID 2>/dev/null || true
        wait $SERVER_PID 2>/dev/null || true
        SERVER_PID=""
    fi
}

trap cleanup_server EXIT

shopt -s nullglob
models=("$MODELS_DIR"/*.gguf "$MODELS_DIR"/*/*.gguf)
mapfile -t BENCHMARK_SCRIPTS < <(find "$TEXT_TO_SQL_DIR" -maxdepth 1 -type f -name "run_benchmark*.py" ! -name "*prompt_variants*" | sort)

for model_path in "${models[@]}"; do
    model_name="$(basename "$model_path" .gguf)"
    model_eval_dir="$RESULTS_BASE_DIR/${model_name}_all_benchmarks_all_prompts"
    mkdir -p "$model_eval_dir"
    
    echo "Starting server for $model_name..."
    "$LLAMA_CPP_PATH/build/bin/llama-server" -m "$model_path" -c 4096 --host "$SERVER_HOST" -ngl "$GPU_LAYERS" --port "$SERVER_PORT" &
    SERVER_PID=$!
    sleep 15
    
    max_attempts=60
    attempt=0
    while [ $attempt -lt $max_attempts ]; do
        response=$(curl -s -w "\n%{http_code}" -X POST "http://${SERVER_HOST}:${SERVER_PORT}/completion" -H "Content-Type: application/json" -d '{"prompt":"SELECT","n_predict":1}' 2>/dev/null)
        http_code=$(echo "$response" | tail -n1)
        if [ "$http_code" = "200" ]; then
            break
        fi
        attempt=$((attempt + 1))
        sleep 3
    done
    
    source "$FT_ENV_ACTIVATE_PATH"
    
    for BENCHMARK_SCRIPT in "${BENCHMARK_SCRIPTS[@]}"; do
        BENCHMARK_NAME=$(basename "$BENCHMARK_SCRIPT" .py | sed 's/^run_benchmark_//' | sed 's/^run_benchmark$/basic/')
        benchmark_dir="$model_eval_dir/$BENCHMARK_NAME"
        mkdir -p "$benchmark_dir"
        
        for variant in "${PROMPT_VARIANTS[@]}"; do
            echo "[$model_name] [$BENCHMARK_NAME] [$variant]"
            
            PRED_FILE="$benchmark_dir/prediction_${variant}.json"
            
            cp "$BENCHMARK_SCRIPT" "${BENCHMARK_SCRIPT}.original_backup"
            
            ORIGINAL_PROMPT=$(grep -n "^PROMPT_TEMPLATE = " "$BENCHMARK_SCRIPT" | head -1)
            if [ -z "$ORIGINAL_PROMPT" ]; then
                mv "${BENCHMARK_SCRIPT}.original_backup" "$BENCHMARK_SCRIPT"
                continue
            fi
            
            START_LINE=$(echo "$ORIGINAL_PROMPT" | cut -d: -f1)
            END_LINE=$START_LINE
            while IFS= read -r line; do
                END_LINE=$((END_LINE + 1))
                if [[ $line == *'"""'* ]] && [ $END_LINE -gt $START_LINE ]; then
                    break
                fi
            done < <(tail -n +$((START_LINE + 1)) "$BENCHMARK_SCRIPT")
            
            head -n $((START_LINE - 1)) "$BENCHMARK_SCRIPT" > "${BENCHMARK_SCRIPT}.tmp"
            echo "${PROMPTS[$variant]}" >> "${BENCHMARK_SCRIPT}.tmp"
            tail -n +$((END_LINE + 1)) "$BENCHMARK_SCRIPT" >> "${BENCHMARK_SCRIPT}.tmp"
            mv "${BENCHMARK_SCRIPT}.tmp" "$BENCHMARK_SCRIPT"
            
            sed -i "s|^PREDICTION_FILE_PATH = .*|PREDICTION_FILE_PATH = \"$PRED_FILE\"|" "$BENCHMARK_SCRIPT"
            
            python "$BENCHMARK_SCRIPT" > /dev/null 2>&1 || true
            
            mv "${BENCHMARK_SCRIPT}.original_backup" "$BENCHMARK_SCRIPT"
            
            if [ -f "$PRED_FILE" ]; then
                source "$CONDA_BASE_PATH/etc/profile.d/conda.sh"
                conda activate "$EVAL_ENV_NAME"
                
                CLEANED_FILE="${benchmark_dir}/prediction_${variant}_cleaned.json"
                EVAL_FILE="${benchmark_dir}/evaluation_${variant}.txt"
                
                clean_script="$TEXT_TO_SQL_DIR/clean_predictions.py"
                # In this repository the cleaner sits one folder above the benchmark scripts.
                [ -f "$clean_script" ] || clean_script="$TEXT_TO_SQL_DIR/../clean_predictions.py"
                if [ -f "$clean_script" ]; then
                    temp_clean="/tmp/clean_$$.py"
                    cp "$clean_script" "$temp_clean"
                    sed -i -e "s|original_file_path = .*|original_file_path = \"$PRED_FILE\"|" -e "s|cleaned_file_path = .*|cleaned_file_path = \"$CLEANED_FILE\"|" "$temp_clean"
                    python "$temp_clean" > /dev/null 2>&1
                    rm "$temp_clean"
                    INPUT_FILE="$CLEANED_FILE"
                else
                    INPUT_FILE="$PRED_FILE"
                fi
                
                python "$PROJECT_DIR/external/EHRSQL/evaluate.py" --db_path "$DB_PATH" --data_file "$DATA_FILE" --pred_file "$INPUT_FILE" > "$EVAL_FILE" 2>&1
                
                conda deactivate
            fi
        done
    done
    
    deactivate
    cleanup_server
done

echo "Complete"
