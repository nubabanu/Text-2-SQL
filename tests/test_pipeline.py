# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json
from pathlib import Path
import sqlite3
from typing import Any
from unittest.mock import patch

import numpy as np

from scripts.benchmarks.prompts import (
    PROMPTS,
    build_completion_payload,
    render_prompt,
    resolve_template,
    stop_tokens_for,
)
from scripts.benchmarks.rag_components import get_dynamic_schema, get_few_shot_examples
from scripts.benchmarks.rag_components_vector_based import (
    _build_schema_index,
    create_table_descriptions,
    extract_foreign_key_relationships,
    get_pruned_schema_vector,
    get_related_tables,
)
from scripts.benchmarks.rag_components_with_schema_pruning import get_pruned_schema
from scripts.benchmarks.run_benchmark_rag_few_shot_similar import (
    encode_examples,
    format_few_shot_examples,
    get_similar_examples,
)
from scripts.check_data_leakage import (
    get_question,
    get_sql,
    load_finetune_jsonl,
    normalize_sql_simple,
    normalize_text,
)
from scripts.classify_questions_difficulty import classify_difficulty
from scripts.clean_predictions import extract_sql_cleverly
from scripts.error_analysis import ErrorAnalyzer
from scripts.validate_ground_truth import validate_ground_truth_queries

SAMPLE_SCHEMA = """CREATE TABLE patients (
    subject_id INT PRIMARY KEY,
    gender TEXT,
    anchor_age INT
);

CREATE TABLE admissions (
    hadm_id INT PRIMARY KEY,
    subject_id INT,
    admittime TEXT,
    FOREIGN KEY (subject_id) REFERENCES patients(subject_id)
);

CREATE TABLE labevents (
    labevent_id INT PRIMARY KEY,
    hadm_id INT,
    itemid INT,
    valuenum REAL,
    FOREIGN KEY (hadm_id) REFERENCES admissions(hadm_id)
);
"""


class _FakeEncoder:
    def encode(self, texts: str | list[str], convert_to_numpy: bool = True) -> np.ndarray:
        del convert_to_numpy
        if isinstance(texts, str):
            single = True
            items = [texts]
        else:
            single = False
            items = list(texts)
        rows: list[list[float]] = []
        for item in items:
            lowered = item.lower()
            rows.append(
                [
                    1.0 if "patient" in lowered or "gender" in lowered else 0.0,
                    1.0 if "admission" in lowered or "admittime" in lowered else 0.0,
                    1.0 if "lab" in lowered or "valuenum" in lowered else 0.0,
                    0.1,
                ]
            )
        arr = np.asarray(rows, dtype=np.float32)
        return arr[0] if single else arr


def test_extract_sql_cleverly_handles_fences_cot_and_ctes() -> None:
    fenced = "Here is the query:\n```sqlite3\nSELECT subject_id FROM patients;\n```"
    assert extract_sql_cleverly(fenced) == "SELECT subject_id FROM patients;"

    cot = (
        "Step 1: We should SELECT from patients.\n"
        "### SQL:\n"
        "SELECT COUNT(DISTINCT subject_id) FROM patients WHERE anchor_age > 65;"
    )
    assert (
        extract_sql_cleverly(cot) == "SELECT COUNT(DISTINCT subject_id) FROM patients WHERE anchor_age > 65;"
    )

    cte_after_cot = (
        "Step 1: consider SELECT hadm_id FROM admissions.\n"
        "### SQL:\n"
        "WITH recent AS (SELECT subject_id FROM admissions) SELECT subject_id FROM recent;"
    )
    assert (
        extract_sql_cleverly(cte_after_cot)
        == "WITH recent AS (SELECT subject_id FROM admissions) SELECT subject_id FROM recent;"
    )

    prose_with = "The query with a join is: SELECT p.subject_id FROM patients p JOIN admissions a ON p.subject_id = a.subject_id"
    assert (
        extract_sql_cleverly(prose_with)
        == "SELECT p.subject_id FROM patients p JOIN admissions a ON p.subject_id = a.subject_id"
    )

    assert extract_sql_cleverly("I cannot answer this clinical question.") == ""


def test_extract_sql_cleverly_preserves_nested_subqueries_and_set_operations() -> None:
    nested = "SELECT subject_id FROM patients WHERE subject_id IN (SELECT subject_id FROM admissions);"
    assert extract_sql_cleverly(nested) == nested

    fenced_nested = f"Here is the query:\n```sql\n{nested}\n```"
    assert extract_sql_cleverly(fenced_nested) == nested

    cot_nested = f"Step 1: We don't want to SELECT every column.\n### SQL:\n{nested}"
    assert extract_sql_cleverly(cot_nested) == nested

    union_sql = "SELECT a FROM t1 UNION SELECT b FROM t2"
    assert extract_sql_cleverly(union_sql) == union_sql
    assert extract_sql_cleverly(f"```sql\n{union_sql}\n```") == union_sql

    set_ops = (
        "Step 1: SELECT from each table.\n"
        "### SQL:\n"
        "SELECT a FROM t1 UNION ALL SELECT b FROM t2 INTERSECT SELECT c FROM t3 EXCEPT SELECT d FROM t4;"
    )
    assert (
        extract_sql_cleverly(set_ops)
        == "SELECT a FROM t1 UNION ALL SELECT b FROM t2 INTERSECT SELECT c FROM t3 EXCEPT SELECT d FROM t4;"
    )

    multi_cte_union = (
        "Step 1: SELECT draft.\n"
        "### SQL:\n"
        "WITH a AS (SELECT id FROM t1), b AS (SELECT id FROM t2 WHERE id IN (SELECT id FROM t3)) "
        "SELECT id FROM a UNION SELECT id FROM b;"
    )
    assert (
        extract_sql_cleverly(multi_cte_union)
        == "WITH a AS (SELECT id FROM t1), b AS (SELECT id FROM t2 WHERE id IN (SELECT id FROM t3)) "
        "SELECT id FROM a UNION SELECT id FROM b;"
    )

    quoted_select = "SELECT subject_id FROM patients WHERE note = 'SELECT (1)' AND subject_id IN (SELECT subject_id FROM admissions);"
    assert extract_sql_cleverly(quoted_select) == quoted_select

    compact_cte = "WITH a AS(SELECT 1) SELECT * FROM a;"
    assert extract_sql_cleverly(compact_cte) == compact_cte

    multiline_quoted = "SELECT '(\n' AS note;\nSELECT subject_id FROM patients;"
    assert extract_sql_cleverly(multiline_quoted) == "SELECT subject_id FROM patients;"

    adjacent_keyword = "SELECT 'SELECT'AS note;"
    assert extract_sql_cleverly(adjacent_keyword) == adjacent_keyword


def test_extract_sql_cleverly_keeps_all_annotated_reference_queries_intact() -> None:
    annotated_path = Path(__file__).resolve().parents[1] / "evaluation_data" / "annotated.json"
    rows = json.loads(annotated_path.read_text(encoding="utf-8"))
    answerable = [row for row in rows if row.get("query") and str(row["query"]).lower() != "null"]
    assert len(answerable) == 931
    for row in answerable:
        expected = row["query"].strip()
        assert extract_sql_cleverly(expected) == expected
        assert extract_sql_cleverly(f"```sql\n{expected}\n```") == expected


def test_error_analyzer_counts_disjoint_syntax_leaves(tmp_path: Path) -> None:
    db_path = tmp_path / "mini.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(SAMPLE_SCHEMA)
    conn.execute("INSERT INTO patients VALUES (1, 'F', 70), (2, 'M', 45);")
    conn.execute("INSERT INTO admissions VALUES (10, 1, '2150-01-01');")
    conn.commit()
    conn.close()

    gt_path = tmp_path / "gt.json"
    gt_items = [
        {"id": "q1", "question": "How many patients?", "query": "SELECT COUNT(*) FROM patients;"},
        {
            "id": "q2",
            "question": "Female patients?",
            "query": "SELECT subject_id FROM patients WHERE gender = 'F';",
        },
        {"id": "q3", "question": "Ages?", "query": "SELECT anchor_age FROM patients;"},
        {"id": "q4", "question": "Admissions?", "query": "SELECT hadm_id FROM admissions;"},
        {"id": "q5", "question": "All ids?", "query": "SELECT subject_id FROM patients;"},
        {"id": "q6", "question": "Empty?", "query": "SELECT subject_id FROM patients;"},
        {"id": "q_null", "question": "Unanswerable?", "query": "null"},
    ]
    gt_path.write_text(json.dumps(gt_items), encoding="utf-8")

    pred_path = tmp_path / "pred.json"
    predictions = {
        "q1": "```sql\nSELECT COUNT(*) FROM patients;\n```",
        "q2": "SELECT subject_id FROM patients WHERE gender = 'M';",
        "q3": "SELECT nonexistent_col FROM patients;",
        "q4": "SELECT hadm_id FROM nonexistent_table;",
        "q5": "SELECT FROM WHERE (",
        "q6": "   ",
        "q_null": "SELECT 1;",
    }
    pred_path.write_text(json.dumps(predictions), encoding="utf-8")

    analyzer = ErrorAnalyzer(str(db_path), str(gt_path), str(pred_path))
    analyzer.output_dir = str(tmp_path / "out")
    analyzer.load_data()
    analyzer.analyze()
    report = analyzer.generate_report()
    analyzer.close()

    assert sum(analyzer.statistics.values()) == 6
    assert analyzer.statistics["correct"] == 1
    assert analyzer.statistics["semantic_error"] == 1
    assert analyzer.statistics["syntax_hallucinated_column"] == 1
    assert analyzer.statistics["syntax_hallucinated_table"] == 1
    assert analyzer.statistics["syntax_malformed"] == 1
    assert analyzer.statistics["no_output"] == 1
    assert "syntax_error" not in analyzer.statistics
    assert analyzer.syntax_error_total() == 3
    assert "Syntax errors:                      3 ( 50.0%)" in report


def test_ground_truth_failure_is_execution_error(tmp_path: Path) -> None:
    db_path = tmp_path / "mini.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(SAMPLE_SCHEMA)
    conn.commit()
    conn.close()

    gt_path = tmp_path / "gt.json"
    gt_path.write_text(
        json.dumps(
            [
                {"id": "q1", "question": "Broken?", "query": "SELECT missing FROM patients;"},
                {
                    "id": "q2",
                    "question": "Ids?",
                    "query": "SELECT subject_id FROM patients;",
                },
                {
                    "id": "q3",
                    "question": "Gold prefix?",
                    "query": "SELECT missing FROM patients; SELECT subject_id FROM patients;",
                },
            ]
        ),
        encoding="utf-8",
    )
    pred_path = tmp_path / "pred.json"
    pred_path.write_text(
        json.dumps(
            {
                "q1": "SELECT subject_id FROM patients;",
                "q2": "SELECT missing FROM patients; SELECT subject_id FROM patients;",
                "q3": "SELECT subject_id FROM patients;",
            }
        ),
        encoding="utf-8",
    )

    analyzer = ErrorAnalyzer(str(db_path), str(gt_path), str(pred_path))
    analyzer.load_data()
    analyzer.analyze()
    analyzer.close()
    # q1: the gold statement fails. q2: the prediction's prefix fails, even though
    # its last statement matches the gold. q3: the gold's prefix fails.
    assert analyzer.statistics["execution_error"] == 3
    assert analyzer.statistics["correct"] == 0
    assert "syntax_hallucinated_column" not in analyzer.statistics
    assert "execution_timeout" not in analyzer.statistics


def test_prefix_sql_splitting_lazy_errors_surrogates_and_transactions(tmp_path: Path) -> None:
    db_path = tmp_path / "mini.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(SAMPLE_SCHEMA)
    conn.commit()
    conn.close()

    overflow_prefix = (
        "WITH vals(x) AS (VALUES (1), (-9223372036854775808)) SELECT abs(x) FROM vals; SELECT 1;"
    )
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(
        json.dumps(
            [
                {"id": "q_quoted", "question": "Quoted semi", "query": "SELECT 1;"},
                {"id": "q_comment", "question": "Comment semi", "query": "SELECT 1;"},
                {"id": "q_overflow", "question": "Lazy overflow", "query": "SELECT 1;"},
                {"id": "q_gold_overflow", "question": "Gold lazy overflow", "query": overflow_prefix},
                {"id": "q_surrogate", "question": "Lone surrogate", "query": "SELECT 1;"},
                {"id": "q_tx_fail", "question": "Failed txn", "query": "SELECT 1;"},
                {"id": "q_tx_next", "question": "Next txn", "query": "SELECT 1;"},
            ]
        ),
        encoding="utf-8",
    )
    pred_path = tmp_path / "pred.json"
    pred_path.write_text(
        json.dumps(
            {
                "q_quoted": "SELECT 'a;b', 'it''s;ok', \"c;d\"; SELECT 1;",
                "q_comment": "SELECT 1 -- semi;here\n; SELECT /* block;semi */ 1; -- trailing",
                "q_overflow": overflow_prefix,
                "q_gold_overflow": "SELECT 1;",
                "q_surrogate": "SELECT '\ud800'; SELECT 1;",
                "q_tx_fail": "BEGIN; SELECT missing FROM patients; ROLLBACK; SELECT 1;",
                "q_tx_next": "BEGIN; SELECT 1; ROLLBACK; SELECT 1;",
            }
        ),
        encoding="utf-8",
    )

    analyzer = ErrorAnalyzer(str(db_path), str(gt_path), str(pred_path))
    analyzer.load_data()
    analyzer.analyze()
    analyzer.close()

    assert analyzer.statistics["correct"] == 3
    assert analyzer.statistics["execution_error"] == 4
    assert sum(analyzer.statistics.values()) == 7
    assert {item["query_id"] for item in analyzer.errors["correct"]} == {
        "q_quoted",
        "q_comment",
        "q_tx_next",
    }
    assert {item["query_id"] for item in analyzer.errors["execution_error"]} == {
        "q_overflow",
        "q_gold_overflow",
        "q_surrogate",
        "q_tx_fail",
    }


def test_validate_ground_truth_queries_executes_readonly(tmp_path: Path) -> None:
    db_path = tmp_path / "gt.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE patients (subject_id INT PRIMARY KEY);")
    conn.execute("INSERT INTO patients VALUES (1);")
    conn.commit()
    conn.close()

    gt_path = tmp_path / "annotated.json"
    gt_path.write_text(
        json.dumps(
            [
                {"id": "1", "question": "Count", "query": "SELECT COUNT(*) FROM patients;"},
                {"id": "2", "question": "Bad", "query": "SELECT missing FROM patients;"},
                {"id": "3", "question": "Null", "query": "null"},
            ]
        ),
        encoding="utf-8",
    )

    summary = validate_ground_truth_queries(db_path, gt_path)
    assert summary["total"] == 2
    assert summary["successful"] == 1
    failed = summary["failed"]
    assert isinstance(failed, list) and len(failed) == 1


def test_classify_difficulty_tiers() -> None:
    assert classify_difficulty("null") == "Unanswerable"
    assert classify_difficulty(None) == "Unanswerable"
    assert classify_difficulty("SELECT subject_id FROM patients WHERE anchor_age > 50;") == "Easy"
    medium_sql = (
        "SELECT p.gender, COUNT(*) FROM patients p "
        "JOIN admissions a ON p.subject_id = a.subject_id "
        "GROUP BY p.gender HAVING COUNT(*) > 1;"
    )
    assert classify_difficulty(medium_sql) == "Medium"
    hard_sql = (
        "SELECT subject_id FROM ("
        "SELECT p.subject_id, DENSE_RANK() OVER (PARTITION BY p.gender ORDER BY a.admittime) AS rnk "
        "FROM patients p JOIN admissions a ON p.subject_id = a.subject_id "
        "JOIN labevents l ON a.hadm_id = l.hadm_id "
        "GROUP BY p.subject_id HAVING COUNT(*) > 2"
        ") WHERE rnk = 1;"
    )
    assert classify_difficulty(hard_sql) == "Hard"


def test_leakage_normalizers_and_jsonl_loader(tmp_path: Path) -> None:
    sample_jsonl = tmp_path / "train.jsonl"
    row = {"text": "### Instruction:\nWrite SQL\n\n### Question:\nHow many   patients?\n\n### SQL:\nSELECT 1"}
    sample_jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")

    loaded = load_finetune_jsonl(sample_jsonl)
    assert len(loaded) == 1
    assert get_question(loaded[0]) == "How many   patients?"
    assert get_sql(loaded[0]) == "SELECT 1"
    assert normalize_text("  How MANY\n patients? ") == "how many patients?"
    assert (
        normalize_sql_simple("SELECT * FROM `patients` WHERE admittime = '2150-01-01 12:00:00' AND age > 65")
        == "select * from patients where admittime = <DATE> and age > <NUM>"
    )


def test_schema_and_vector_retrieval_helpers(tmp_path: Path) -> None:
    db_path = tmp_path / "schema.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(SAMPLE_SCHEMA)
    conn.close()

    dyn_schema = get_dynamic_schema(str(db_path))
    assert "CREATE TABLE patients" in dyn_schema
    assert "\\n" not in dyn_schema

    ex_path = tmp_path / "examples.json"
    examples = [
        {"question": "How many patients?", "query": "SELECT COUNT(*) FROM patients;"},
        {"question": "List lab values", "query": "SELECT valuenum FROM labevents;"},
    ]
    ex_path.write_text(json.dumps(examples), encoding="utf-8")
    formatted = get_few_shot_examples(str(ex_path), k=2)
    assert "\\n" not in formatted
    assert "Question: " in formatted

    keyword_pruned = get_pruned_schema(SAMPLE_SCHEMA, "Show gender from patients")
    assert "CREATE TABLE patients" in keyword_pruned
    assert "CREATE TABLE labevents" not in keyword_pruned

    stmts = [s + ";" for s in SAMPLE_SCHEMA.strip().split(";") if s.strip()]
    descriptions = create_table_descriptions(stmts)
    assert len(descriptions) == 3
    fks = extract_foreign_key_relationships(stmts)
    assert fks["admissions"] == ["patients"]
    assert get_related_tables({"patients"}, fks) == {"patients", "admissions"}

    _build_schema_index.cache_clear()
    fake_encoder = _FakeEncoder()
    with patch(
        "scripts.benchmarks.rag_components_vector_based.get_embedding_model",
        return_value=fake_encoder,
    ):
        vec_pruned = get_pruned_schema_vector(
            SAMPLE_SCHEMA,
            "What is the patient gender?",
            top_k=1,
            threshold=0.5,
            include_related=True,
        )
    assert "CREATE TABLE patients" in vec_pruned
    assert "CREATE TABLE admissions" in vec_pruned
    assert "CREATE TABLE labevents" not in vec_pruned

    emb_matrix = encode_examples(examples, model=fake_encoder)
    top_ex = get_similar_examples(
        "lab test valuenum",
        examples,
        1,
        example_embeddings=emb_matrix,
        model=fake_encoder,
    )
    assert len(top_ex) == 1
    assert top_ex[0]["question"] == "List lab values"
    assert "### SQL:" in format_few_shot_examples(top_ex)


def test_prompts_variants_render_and_choose_stop_tokens() -> None:
    default_tpl = "### Schema:\n{important_tables}\n{full_schema}\n{few_shot_examples}\n### Question:\n{question}\n### SQL:\n"
    for variant in ["default", *PROMPTS.keys()]:
        tpl = resolve_template(variant, default_tpl)
        rendered = render_prompt(
            tpl,
            question="How many admissions?",
            important_tables="-- IMPORTANT TABLES:\nCREATE TABLE admissions (hadm_id INT);",
            full_schema=SAMPLE_SCHEMA,
            examples="### Question:\nQ1\n\n### SQL:\nSELECT 1;",
        )
        assert "How many admissions?" in rendered
        assert "CREATE TABLE admissions" in rendered
        assert "SELECT 1;" in rendered

        payload: dict[str, Any] = build_completion_payload(rendered, template=tpl)
        assert payload["temperature"] == 0.0
        stops = stop_tokens_for(tpl)
        if variant == "chain_of_thought":
            assert "###" not in stops
            assert "### Question:" in stops
        else:
            assert "###" in stops


def test_duplicate_counts_must_match() -> None:
    analyzer = ErrorAnalyzer.__new__(ErrorAnalyzer)
    assert analyzer._compare_results([(1,), (1,), (2,)], [(1,), (2,), (2,)]) is False
    assert analyzer._compare_results([(2,), (1,)], [(1,), (2,)]) is True
