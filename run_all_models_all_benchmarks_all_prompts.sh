#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$SCRIPT_DIR}"
MODELS_DIR="${MODELS_DIR:-$PROJECT_DIR/models}"
LLAMA_CPP_PATH="${LLAMA_CPP_PATH:-$PROJECT_DIR/external/llama.cpp}"
BENCHMARKS_DIR="${BENCHMARKS_DIR:-$PROJECT_DIR/scripts/benchmarks}"
RESULTS_BASE_DIR="${RESULTS_BASE_DIR:-$PROJECT_DIR/evaluation_results}"
DB_PATH="${DB_PATH:-$PROJECT_DIR/evaluation_data/mimic_iv.sqlite}"
DATA_FILE="${DATA_FILE:-$PROJECT_DIR/evaluation_data/annotated.json}"
EHRSQL_EVAL_SCRIPT="${EHRSQL_EVAL_SCRIPT:-$PROJECT_DIR/external/EHRSQL/evaluate.py}"
FT_ENV_ACTIVATE_PATH="${FT_ENV_ACTIVATE_PATH:-$PROJECT_DIR/ft-env/bin/activate}"
CONDA_BASE_PATH="${CONDA_BASE_PATH:-}"
EVAL_ENV_NAME="${EVAL_ENV_NAME:-ehrsql_eval}"
SERVER_HOST="${SERVER_HOST:-127.0.0.1}"
SERVER_PORT="${SERVER_PORT:-8081}"
GPU_LAYERS="${GPU_LAYERS:-999}"

PROMPT_VARIANTS=(
    "baseline"
    "chain_of_thought"
    "instruction_driven"
    "schema_explanation"
    "minimal"
    "role_enhanced"
    "detailed_cot"
)

SERVER_PID=""
cleanup_server() {
    if [ -n "$SERVER_PID" ]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
}
trap cleanup_server EXIT

cd "$PROJECT_DIR"
shopt -s nullglob
models=("$MODELS_DIR"/*.gguf "$MODELS_DIR"/*/*.gguf)
mapfile -t BENCHMARK_SCRIPTS < <(find "$BENCHMARKS_DIR" -maxdepth 1 -type f -name "run_benchmark*.py" ! -name "*prompt_variants*" | sort)

if [ "${#models[@]}" -eq 0 ]; then
    echo "No GGUF models found under $MODELS_DIR" >&2
    exit 1
fi

for model_path in "${models[@]}"; do
    model_name="$(basename "$model_path" .gguf)"
    model_eval_dir="$RESULTS_BASE_DIR/${model_name}_all_benchmarks_all_prompts"
    mkdir -p "$model_eval_dir"

    echo "Starting server for $model_name..."
    "$LLAMA_CPP_PATH/build/bin/llama-server" \
        -m "$model_path" \
        -c 4096 \
        --host "$SERVER_HOST" \
        -ngl "$GPU_LAYERS" \
        --port "$SERVER_PORT" &
    SERVER_PID=$!
    sleep 5

    max_attempts=60
    attempt=0
    server_ready=0
    while [ "$attempt" -lt "$max_attempts" ]; do
        http_code=$(curl -s -o /dev/null -w "%{http_code}" \
            -X POST "http://${SERVER_HOST}:${SERVER_PORT}/completion" \
            -H "Content-Type: application/json" \
            -d '{"prompt":"SELECT","n_predict":1,"temperature":0.0}' 2>/dev/null || true)
        if [ "$http_code" = "200" ]; then
            server_ready=1
            break
        fi
        attempt=$((attempt + 1))
        sleep 3
    done

    if [ "$server_ready" -ne 1 ]; then
        echo "llama-server failed to become ready for $model_name" >&2
        cleanup_server
        exit 1
    fi

    if [ -f "$FT_ENV_ACTIVATE_PATH" ]; then
        # shellcheck disable=SC1090
        source "$FT_ENV_ACTIVATE_PATH"
    fi

    for BENCHMARK_SCRIPT in "${BENCHMARK_SCRIPTS[@]}"; do
        BENCHMARK_NAME=$(basename "$BENCHMARK_SCRIPT" .py | sed 's/^run_benchmark_//' | sed 's/^run_benchmark$/basic/')
        benchmark_dir="$model_eval_dir/$BENCHMARK_NAME"
        mkdir -p "$benchmark_dir"

        for variant in "${PROMPT_VARIANTS[@]}"; do
            echo "[$model_name] [$BENCHMARK_NAME] [$variant]"
            PRED_FILE="$benchmark_dir/prediction_${variant}.json"
            RUN_LOG="$benchmark_dir/run_${variant}.log"

            python "$BENCHMARK_SCRIPT" \
                --prompt-variant "$variant" \
                --prediction-file "$PRED_FILE" \
                --server-url "http://${SERVER_HOST}:${SERVER_PORT}/completion" \
                --temperature 0.0 >"$RUN_LOG" 2>&1

            if [ -f "$PRED_FILE" ]; then
                CLEANED_FILE="${benchmark_dir}/prediction_${variant}_cleaned.json"
                EVAL_FILE="${benchmark_dir}/evaluation_${variant}.txt"

                python "$PROJECT_DIR/scripts/clean_predictions.py" \
                    --input "$PRED_FILE" \
                    --output "$CLEANED_FILE"

                if [ -f "$EHRSQL_EVAL_SCRIPT" ]; then
                    if [ -n "$CONDA_BASE_PATH" ] && [ -f "$CONDA_BASE_PATH/etc/profile.d/conda.sh" ]; then
                        # shellcheck disable=SC1091
                        source "$CONDA_BASE_PATH/etc/profile.d/conda.sh"
                        conda activate "$EVAL_ENV_NAME"
                        python "$EHRSQL_EVAL_SCRIPT" \
                            --db_path "$DB_PATH" \
                            --data_file "$DATA_FILE" \
                            --pred_file "$CLEANED_FILE" >"$EVAL_FILE" 2>&1
                        conda deactivate
                    else
                        python "$EHRSQL_EVAL_SCRIPT" \
                            --db_path "$DB_PATH" \
                            --data_file "$DATA_FILE" \
                            --pred_file "$CLEANED_FILE" >"$EVAL_FILE" 2>&1
                    fi
                fi
            fi
        done
    done

    if [ "$(type -t deactivate || true)" = "function" ]; then
        deactivate
    fi
    cleanup_server
done

echo "Complete"
