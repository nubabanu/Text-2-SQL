# Architecture and Evaluation Decisions

## 1. Official EHRSQL Execution F1 Kept Untouched; Error Taxonomy Separated

- **Context:** EHRSQL 2024 includes 232 unanswerable clinical questions (`query == "null"`) alongside 931 answerable SQL queries. Headline model scores must remain directly comparable to the shared-task leaderboard.
- **Decision:** All reported Execution F1 scores in `README.md` come strictly from the unmodified official EHRSQL `evaluate.py`. Diagnostic breakdown (`scripts/error_analysis.py`) runs separately on answerable queries using strictly disjoint leaf categories (`correct`, `semantic_error`, `syntax_hallucinated_column`, `syntax_hallucinated_table`, `syntax_malformed`, `syntax_other`, `no_output`, `error_message`, `query_too_long`, `execution_error`) so category counts sum to the exact evaluated sample size. There is no query timeout. A ground-truth SQLite error is `execution_error`, and so is a prediction whose statement before the answer fails.

## 2. Prompt Rendering and Stop-Token Selection (`scripts/benchmarks/prompts.py`)

- **Context:** Six of the seven prompt variants end with `### SQL:` or `SQL query:`, where `"###"` is a safe stop sequence. The `chain_of_thought` variant ends with `### Step 1 - Relevant tables:`, so stopping on bare `"###"` truncates generation before `### Step 2` or `### SQL:` is emitted. In addition, mutating Python files in place with `sed` to swap prompt templates hid template placeholder mismatches across strategies.
- **Decision:** Centralize all seven prompt templates and stop-token rules in `scripts/benchmarks/prompts.py`. Runners accept `--prompt-variant` and `--prediction-file` directly on the CLI, set `temperature = 0.0` by default, and switch from bare `"###"` to section-level stop markers (`"### Instruction:"`, `"### Question:"`, `"### Database Schema:"`) whenever the prompt template does not end with a SQL header.

## 3. Lazy Embedding Initialization and Precomputed Corpus Vectors

- **Context:** Instantiating `SentenceTransformer("all-MiniLM-L6-v2")` at module import time downloaded weights on import and loaded two separate encoder instances in hybrid vector strategies; re-encoding all 4,674 training questions and 26 schema table descriptions inside the 1,163-question loop dominated wall-clock runtime.
- **Decision:** Cache the encoder instance via `@lru_cache`, index schema table descriptions once per `(schema_sql, model_name)`, and precompute L2-normalized training-question embeddings once before the evaluation loop. Vector-pruned strategies pass the embedding-selected tables (plus foreign-key neighbours) as the prompt schema, falling back to the full schema only when no table crosses the cosine threshold.

## 4. Retaining Official Test Split While Auditing Fine-Tuning Overlap

- **Context:** Auditing `train_data/finetune_data.jsonl` against `evaluation_data/annotated.json` (`scripts/check_data_leakage.py`) showed zero identical questions (`0.00 %`), `10.06 %` canonical AST matches, and `57.35 %` normalized SQL template matches because EHRSQL generates train and test splits from shared clinical query templates.
- **Decision:** Keep the official 1,163-question evaluation split intact so zero-shot, RAG, and fine-tuned numbers remain on the exact same denominator, and report the fine-tuned Execution F1 gains (`+0.85` points on Arctic 7B, `+0.67` on OmniSQL 7B) explicitly as upper bounds in `README.md`.
