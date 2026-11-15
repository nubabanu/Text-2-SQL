# Text-to-SQL for medical database queries

Code of my bachelor thesis (Philipps-Universität Marburg, November 2025). The question: how far do open language models get on text-to-SQL for hospital data, and which techniques really help?

## Result

- **Benchmark:** 1,163 questions of the EHRSQL 2024 shared task on the MIMIC-IV demo database, scored with the official execution-based metric.
- **Models:** open 7B to 15B models served with llama.cpp, quantised (Q4_K_S, Q8_0) and in f16.
- **Best:** 33.14 % Execution F1, reached by Arctic-Text2SQL-R1 7B in f16 with simple RAG.
- Bigger was not better: the 14B and 15B models did not reliably beat the 7B ones.
- Few-shot examples picked by similarity often made things worse: more syntax errors and lower scores.
- After QLoRA fine-tuning, retrieved context became redundant or even harmful.

## What is here

| Path | What it does |
|---|---|
| `scripts/benchmarks/run_benchmark.py` | Zero-shot with the full schema |
| `scripts/benchmarks/run_benchmark_rag*.py` | RAG variants: schema read from the database, tables ordered by the question, random or similar few-shot examples, tables selected by embedding |
| `scripts/run_finetune_python.py`, `scripts/merge_lora_fp16.py` | QLoRA fine-tuning (4-bit, r = 8) and merging the adapter |
| `scripts/check_data_leakage.py` | Compares the fine-tuning data with the test set: same question, same SQL after masking literals, same canonical SQL, similar question embedding |
| `scripts/validate_ground_truth.py` | Runs every gold query against the database |
| `scripts/classify_questions_difficulty.py`, `scripts/error_analysis.py` | Difficulty classes and error categories |
| `run_all_models_all_benchmarks_all_prompts.sh` | Runs every model with every benchmark script and prompt, then the EHRSQL evaluator |

## Data

Questions and gold queries come from [EHRSQL 2024](https://github.com/glee4810/ehrsql-2024). The database is the MIMIC-IV demo; it is not included here. Build `mimic_iv.sqlite` with the preprocessing scripts of the EHRSQL 2024 repository and put it into `evaluation_data/`.

## State

This is the code as it ran for the thesis on a university server. Paths in the scripts point to that machine and need changing before a run.
