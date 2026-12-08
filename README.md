# Text-to-SQL for medical database queries

Can open language models that fit on one GPU turn a clinician's question into correct SQL on hospital data, and which techniques really help? This is the code of my bachelor thesis at Philipps-Universität Marburg (submitted 14 November 2025).

As reported in the thesis, the best one, Arctic-Text2SQL-R1 7B in f16, reached 33.14 % Execution F1 on the 1,163 questions of the EHRSQL 2024 shared task (MIMIC-IV demo). Its 4-bit version lost 1.33 points, and differences of one or two points sit inside the spread of three runs of Arctic 7B Q4_K_S with no retrieval (28.75 %, 30.09 % and 31.42 %). Fine-tuning moved the best score by less than one point. OmniSQL 14B stayed below its 7B version: the 14B model in 8-bit (Q8_0) reached 26.93 % and its 7B version 31.61 %, so the precisions differ. The full table is under [Results at a glance](#results-at-a-glance).

To reproduce: `bash run_all_models_all_benchmarks_all_prompts.sh` on one NVIDIA A10 (23 GB), after building the database and the evaluator as described under [Running it](#running-it).

## Results at a glance

- **Benchmark:** 1,163 questions of the EHRSQL 2024 shared task on the MIMIC-IV demo database. 232 of them have no answer in the data.
- **Metric:** Execution F1 from the official evaluator: the predicted SQL is run and its result is compared with the gold result.
- **Reading the table:** each model ran with seven retrieval strategies. "Best" is the best of the seven, "Mean" the average over all seven.

| Model | Size, precision | Best Execution F1 | Reached with | Mean |
|---|---|---|---|---|
| Arctic-Text2SQL-R1 | 7B, f16 | **33.14 %** | schema from the database + 3 random examples | 25.30 % |
| Arctic-Text2SQL-R1 | 7B, Q4_K_S | 31.81 % | tables picked by embedding | 25.03 % |
| Arctic-Text2SQL-R1, fine-tuned | 7B | 32.66 % | no retrieval | 25.66 % |
| OmniSQL | 7B, f16 | 31.61 % | tables picked by embedding | 23.96 % |
| OmniSQL | 7B, Q4_K_S | 29.61 % | no retrieval | 22.96 % |
| OmniSQL, fine-tuned | 7B | 30.28 % | tables picked by keyword | 23.84 % |
| OmniSQL | 14B, Q8_0 | 26.93 % | tables picked by embedding | 22.34 % |
| OmniSQL, fine-tuned | 14B, Q8_0 | 27.22 % | no retrieval | 22.66 % |
| CodeS | 7B, f16 | 10.79 % | schema from the database + 3 random examples | 9.32 % |
| CodeS | 7B, Q4_K_S | 14.90 % | keyword tables + 3 random examples | 12.81 % |
| CodeS, fine-tuned | 7B | 10.51 % | no retrieval | 8.83 % |
| CodeS | 15B, Q8_0 | 9.36 % | keyword tables + 3 similar examples | 7.90 % |

## What the numbers say

1. **Bigger was not better.** OmniSQL 14B in 8-bit reached 26.93 %, its 7B version 31.61 %. CodeS 15B stayed below CodeS 7B as well.
2. **4-bit quantisation cost little for the strong models:** 1.33 points for Arctic and 2.00 points for OmniSQL, compared with f16.
3. **Fine-tuning barely moved the best score:** +0.85 points for Arctic and +0.67 for OmniSQL over their 4-bit base models. Even these gains are upper bounds, see the leakage check below.
4. **Examples picked by similarity backfired.** With three training questions retrieved by similarity, the 7B models in f16 fell to about 12 % (Arctic 11.75 % and 12.70 %, OmniSQL 12.13 % and 11.94 %), and more than 91 % of their outputs were syntax errors. Three random examples did less damage (25.60 % and 24.74 %).
5. **The hard part is meaning, not syntax.** For the best model, semantic errors were the largest error class (60.5 % for the Arctic baseline).
6. **The models guess instead of declining.** For the Arctic f16 baseline, execution recall was 35.02 % and precision 28.03 %: it attempts almost every question and has no way to decline, so many attempts are wrong.
7. **Prompt wording matters.** A plain chain-of-thought prompt averaged 13.88 % across all models; the other six prompt variants averaged between 20.46 % and 23.86 %.

## How far to trust the numbers

**Run-to-run variation.** Three runs of one configuration (Arctic 7B Q4_K_S, no retrieval) gave 28.75 %, 30.09 % and 31.42 %. Differences of one or two points between rows are inside that spread.

**Evaluator check.** All 931 answerable gold queries were run again through the same pipeline; 924 executed. The evaluator's answerability score was identical in every run (88.92 %). The evaluation set and the official evaluator were left unchanged.

**Leakage between fine-tuning data and test set** (`scripts/check_data_leakage.py`, 4,674 training pairs against 1,163 test questions):

| Criterion | Test questions affected |
|---|---|
| Same question text | 0 (0.00 %) |
| Same SQL after normalising | 667 (57.35 %) |
| Same canonical SQL tree | 117 (10.06 %) |
| A training question with cosine similarity of 0.85 or more | 601 (51.68 %) |
| Flagged by at least one criterion | 797 (68.53 %) |

The test set is the official one, so nothing was removed from it. The scores of the fine-tuned models therefore contain memorisation and are upper bounds.

## How it works

```mermaid
flowchart LR
  M[Model weights] --> Q[Convert and quantise with llama.cpp]
  Q --> S[llama-server]
  D[Question and schema] --> B[Benchmark script: 7 retrieval strategies, 7 prompt variants]
  B --> S
  S --> C[Clean the prediction]
  C --> E[EHRSQL 2024 evaluator runs the SQL on MIMIC-IV demo]
  E --> R[Execution F1 and error analysis]
```

The seven retrieval strategies:

| Script in `scripts/benchmarks/` | Schema in the prompt | Examples in the prompt |
|---|---|---|
| `run_benchmark.py` | full schema from a file | none |
| `run_benchmark_rag.py` | read from the database | 3 random |
| `run_benchmark_rag_with_schema_pruning.py` | tables named in the question first, then the full schema | none |
| `run_benchmark_rag_zero_shot_vector.py` | tables picked by embedding similarity, plus foreign-key neighbours | none |
| `run_benchmark_rag_few_shot_random.py` | tables named in the question first | 3 random |
| `run_benchmark_rag_few_shot_similar.py` | tables named in the question first | 3 most similar training questions |
| `run_benchmark_rag_few_shot_similar_vector.py` | tables picked by embedding similarity | 3 most similar training questions |

Fine-tuning is QLoRA: the base model is loaded in 4-bit (NF4), LoRA rank 8, alpha 16, dropout 0.05 on all linear layers, learning rate 2e-4, 3 epochs, effective batch size 4. The adapter is then merged and converted for llama.cpp.

## What is here

| Path | What it does |
|---|---|
| `scripts/benchmarks/` | The seven benchmark scripts above and their retrieval helpers |
| `scripts/run_finetune_python.py`, `scripts/merge_lora_fp16.py` | QLoRA fine-tuning and merging the adapter |
| `scripts/check_data_leakage.py` | The leakage check above |
| `scripts/validate_ground_truth.py` | Runs every gold query against the database |
| `scripts/classify_questions_difficulty.py`, `scripts/error_analysis.py` | Difficulty classes and error categories |
| `scripts/clean_predictions.py` | Strips everything but the SQL from a model's output |
| `run_all_models_all_benchmarks_all_prompts.sh` | Runs every model with every benchmark script and prompt variant, then the evaluator |
| `evaluation_data/`, `train_data/` | Questions, gold queries, schema and the fine-tuning pairs |
| `ehrsql_eval.yml` | Conda environment of the evaluator |

## Running it

1. **Database.** The MIMIC-IV demo database is not included. Build `mimic_iv.sqlite` with the preprocessing scripts of the [EHRSQL 2024 repository](https://github.com/glee4810/ehrsql-2024) and put it into `evaluation_data/`.
2. **Evaluator.** The scores come from `evaluate.py` of the EHRSQL repository. Clone it and create its environment with `conda env create -f ehrsql_eval.yml`.
3. **Models.** Convert the models to GGUF with llama.cpp and put the files into `models/`. The run script starts `llama-server` for each file by itself (context 4096, port 8081).
4. **Paths.** `run_all_models_all_benchmarks_all_prompts.sh` defaults all paths relative to the repository root; override `MODELS_DIR`, `LLAMA_CPP_PATH`, `EHRSQL_EVAL_SCRIPT`, `CONDA_BASE_PATH`, or `SERVER_PORT` via environment variables when needed.
5. **Run.** `bash run_all_models_all_benchmarks_all_prompts.sh` goes through every model, strategy and prompt variant and writes one `evaluation_<prompt>.txt` per combination into `evaluation_results/`.

A single strategy can also be run by hand: start `llama-server` on port 8081 and run one script from `scripts/benchmarks/`, for example `python scripts/benchmarks/run_benchmark.py --prompt-variant baseline`.

Everything ran on one NVIDIA A10 GPU with 23 GB of memory.

## Post-thesis maintenance

The tables above report the exact November 2025 thesis runs unchanged. Subsequent maintenance cleaned up the scripts for standalone use without re-running the GPU sweep:

- Removed machine-specific paths and added CLI flags (`--prompt-variant`, `--prediction-file`, `--server-url`, `--temperature 0.0`) across `scripts/benchmarks/` and `scripts/`, replacing in-place `sed` template edits in `run_all_models_all_benchmarks_all_prompts.sh`.
- Centralised prompt rendering and stop sequences in `scripts/benchmarks/prompts.py` so `chain_of_thought` no longer halts on bare `###` before reaching `### SQL:`, and aligned the two `*_vector.py` runners with the table description above so they send the embedding-pruned schema rather than appending the full schema underneath.
- Made `SentenceTransformer` loading lazy and cached schema and training-question embeddings outside the 1,163-question loop.
- Made leaf error counts in `scripts/error_analysis.py` strictly disjoint (`syntax_hallucinated_column`, `syntax_hallucinated_table`, `syntax_malformed`, `syntax_other`) so syntax errors are not counted twice in the summary denominator.

## Limits

- One GPU, so the larger models ran only in 8-bit.
- One dataset and one schema. Results may differ on other databases.
- The overlap between fine-tuning data and test set described above.

## Thesis

"Text-to-SQL Translation for Medical Database Queries", bachelor thesis, Philipps-Universität Marburg, 14 November 2025. Supervisors: Prof. Dr. Thorsten Papenbrock and Prof. Dr. Elmar Tischhauser.

## Licence

The code is MIT, see [LICENSE](LICENSE). The questions and queries in `evaluation_data/` and `train_data/` come from the [EHRSQL 2024 shared task](https://github.com/glee4810/ehrsql-2024) (CC BY 4.0), built on the MIMIC-IV demo database (Open Data Commons ODbL v1.0), and keep those licences.

**Author:** [Zuhal Karadavut (Zuhal Sicim · @zuhalsicim)](https://zuhalsicimkaradavut.com)
