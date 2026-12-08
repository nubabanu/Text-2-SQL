# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

try:
    import jsonlines
except ImportError:
    jsonlines = None

sqlglot: Any
try:
    import sqlglot as _sqlglot

    sqlglot = _sqlglot
except ImportError:
    sqlglot = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer = None
    cosine_similarity = None


def load_finetune_jsonl(path: Path) -> list[dict[str, Any]]:
    if jsonlines is not None:
        with jsonlines.open(path, "r") as reader:
            return list(reader)
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_eval_json(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)

    if isinstance(raw, dict) and "data" in raw:
        return list(raw["data"])
    if isinstance(raw, list):
        return raw
    raise ValueError("Unsupported eval JSON format")


def get_question(d: dict[str, Any]) -> str | None:
    if "text" in d:
        text = str(d["text"])
        q_start = text.find("### Question:\n")
        if q_start != -1:
            q_start += len("### Question:\n")
            q_end = text.find("\n\n### SQL:\n", q_start)
            if q_end != -1:
                return text[q_start:q_end].strip()
    for key in ("question", "question_text", "query_text", "nlq"):
        if key in d and isinstance(d[key], str):
            return str(d[key])
    return None


def get_sql(d: dict[str, Any]) -> str | None:
    if "text" in d:
        text = str(d["text"])
        sql_start = text.find("### SQL:\n")
        if sql_start != -1:
            sql_start += len("### SQL:\n")
            return text[sql_start:].strip()
    for key in ("sql", "query", "sql_query", "gold_sql"):
        if key in d and isinstance(d[key], str):
            return str(d[key])
    return None


def get_id(d: dict[str, Any], fallback_prefix: str) -> str:
    for key in ("id", "uid", "qid", "uuid"):
        if key in d and isinstance(d[key], str | int):
            return str(d[key])
    digest = hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return f"{fallback_prefix}_{digest}"


WS_RE = re.compile(r"\s+")
NUM_RE = re.compile(r"(\b\d+(\.\d+)?\b)")
DATE_RE = re.compile(r"('\d{4}-\d{2}-\d{2}( \d{2}:\d{2}:\d{2})?'|\"\d{4}-\d{2}-\d{2}( \d{2}:\d{2}:\d{2})?\")")
STR_RE = re.compile(r"('([^']|\\')*'|\"([^\"]|\\\")*\")")


def normalize_text(s: str | None) -> str:
    if not s:
        return ""
    return WS_RE.sub(" ", s.lower()).strip()


def normalize_sql_simple(sql: str | None) -> str:
    if not sql:
        return ""
    s = sql.lower().replace("`", "").replace("[", "").replace("]", "")
    s = DATE_RE.sub("<DATE>", s)
    s = STR_RE.sub("<STR>", s)
    s = NUM_RE.sub("<NUM>", s)
    return WS_RE.sub(" ", s).strip()


def canonicalize_sql_ast(sql: str) -> str | None:
    if not sqlglot:
        return None
    try:
        expr = sqlglot.parse_one(sql, read="sqlite")
        return str(expr.sql(dialect="sqlite", pretty=False))
    except sqlglot.errors.SqlglotError:
        return None


def extract_tables_with_sqlglot(sql: str) -> list[str]:
    if not sqlglot:
        return []
    try:
        expr = sqlglot.parse_one(sql, read="sqlite")
        return sorted({t.sql() for t in expr.find_all(sqlglot.expressions.Table)})
    except sqlglot.errors.SqlglotError:
        return []


def cosine_topk(matrix_a: Any, matrix_b: Any, topk: int = 3) -> tuple[Any, Any]:
    assert np is not None
    sims = matrix_a @ matrix_b.T
    idx = np.argpartition(-sims, kth=min(topk, sims.shape[1] - 1), axis=1)[:, :topk]
    sorted_idx = np.take_along_axis(idx, np.argsort(-np.take_along_axis(sims, idx, axis=1)), axis=1)
    sorted_sims = np.take_along_axis(sims, sorted_idx, axis=1)
    return sorted_idx, sorted_sims


def _prepare_rows(items: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in items:
        q = get_question(item)
        s = get_sql(item)
        if not q and not s:
            continue
        q_str = q or ""
        s_str = s or ""
        q_norm = normalize_text(q_str)
        sql_norm = normalize_sql_simple(s_str)
        rows.append(
            {
                "id": get_id(item, prefix),
                "question": q_str,
                "sql": s_str,
                "q_norm": q_norm,
                "sql_norm": sql_norm,
                "sql_ast": canonicalize_sql_ast(s_str),
                "tables": extract_tables_with_sqlglot(s_str),
                "q_hash": hashlib.sha256(q_norm.encode("utf-8")).hexdigest(),
                "sql_hash": hashlib.sha256(sql_norm.encode("utf-8")).hexdigest(),
            }
        )
    return rows


def _find_hash_and_ast_pairs(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    q_index: dict[str, list[int]] = {}
    sql_index: dict[str, list[int]] = {}
    ast_index: dict[str, list[int]] = {}

    for idx, row in enumerate(train_rows):
        q_index.setdefault(row["q_hash"], []).append(idx)
        sql_index.setdefault(row["sql_hash"], []).append(idx)
        if sqlglot and row["sql_ast"]:
            ast_index.setdefault(row["sql_ast"], []).append(idx)

    exact_q = [(i, j) for j, r in enumerate(eval_rows) for i in q_index.get(r["q_hash"], ())]
    exact_sql = [(i, j) for j, r in enumerate(eval_rows) for i in sql_index.get(r["sql_hash"], ())]
    ast_pairs = [
        (i, j) for j, r in enumerate(eval_rows) if r["sql_ast"] for i in ast_index.get(r["sql_ast"], ())
    ]
    return exact_q, exact_sql, ast_pairs


def _find_similarity_pairs(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    emb_model: str,
    topk: int,
    sim_borderline: float,
) -> list[tuple[int, int, float]]:
    pairs: list[tuple[int, int, float]] = []
    if emb_model and SentenceTransformer and np is not None:
        model = SentenceTransformer(emb_model)
        train_vecs = model.encode(
            [r["q_norm"] for r in train_rows],
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        eval_vecs = model.encode(
            [r["q_norm"] for r in eval_rows],
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        idxs, sims = cosine_topk(np.asarray(eval_vecs), np.asarray(train_vecs), topk=topk)
        for j in range(len(eval_rows)):
            for rank in range(min(topk, idxs.shape[1])):
                score = float(sims[j, rank])
                if score >= sim_borderline:
                    pairs.append((int(idxs[j, rank]), j, score))
        return pairs

    if TfidfVectorizer and cosine_similarity:
        texts = [r["q_norm"] for r in train_rows] + [r["q_norm"] for r in eval_rows]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit_transform(texts)
        sims = cosine_similarity(vec[len(train_rows) :], vec[: len(train_rows)])
        for j in range(len(eval_rows)):
            for i in sims[j].argsort()[::-1][:topk]:
                score = float(sims[j, i])
                if score >= (sim_borderline - 0.05):
                    pairs.append((int(i), j, score))
    return pairs


def _table_jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def _format_pair_row(
    tr: dict[str, Any],
    ev: dict[str, Any],
    tag: str,
    sim_score: float | None = None,
) -> dict[str, str]:
    return {
        "tag": tag,
        "train_id": str(tr["id"]),
        "eval_id": str(ev["id"]),
        "q_sim": f"{sim_score:.4f}" if sim_score is not None else "",
        "exact_q": str(int(tr["q_hash"] == ev["q_hash"])),
        "exact_sql_norm": str(int(tr["sql_hash"] == ev["sql_hash"])),
        "ast_equal": str(int(bool(tr["sql_ast"]) and tr["sql_ast"] == ev["sql_ast"])),
        "table_jaccard": f"{_table_jaccard(tr['tables'], ev['tables']):.4f}",
        "train_question": str(tr["question"]),
        "eval_question": str(ev["question"]),
        "train_sql": str(tr["sql"]),
        "eval_sql": str(ev["sql"]),
    }


CSV_COLUMNS = [
    "tag",
    "train_id",
    "eval_id",
    "q_sim",
    "exact_q",
    "exact_sql_norm",
    "ast_equal",
    "table_jaccard",
    "train_question",
    "eval_question",
    "train_sql",
    "eval_sql",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train_data/finetune_data.jsonl", type=str)
    ap.add_argument("--eval", default="evaluation_data/annotated.json", type=str)
    ap.add_argument("--out_csv", default="leakage_report.csv", type=str)
    ap.add_argument(
        "--emb",
        default="all-MiniLM-L6-v2",
        type=str,
        help="SentenceTransformer model. Set to '' to disable embeddings.",
    )
    ap.add_argument("--topk", default=3, type=int)
    ap.add_argument("--sim_strong", default=0.90, type=float)
    ap.add_argument("--sim_borderline", default=0.85, type=float)
    args = ap.parse_args()

    train_path = Path(args.train)
    eval_path = Path(args.eval)
    if not train_path.exists() or not eval_path.exists():
        print(f"Missing paths: {train_path} or {eval_path}", file=sys.stderr)
        sys.exit(1)

    train_rows = _prepare_rows(load_finetune_jsonl(train_path), "train")
    eval_rows = _prepare_rows(load_eval_json(eval_path), "eval")

    exact_q_pairs, exact_sql_pairs, ast_pairs = _find_hash_and_ast_pairs(train_rows, eval_rows)
    emb_pairs = _find_similarity_pairs(
        train_rows,
        eval_rows,
        emb_model=args.emb,
        topk=args.topk,
        sim_borderline=args.sim_borderline,
    )

    rows_out: list[dict[str, str]] = []
    for i, j in exact_q_pairs:
        rows_out.append(_format_pair_row(train_rows[i], eval_rows[j], "exact_question"))
    for i, j in exact_sql_pairs:
        rows_out.append(_format_pair_row(train_rows[i], eval_rows[j], "exact_sql"))
    for i, j in ast_pairs:
        rows_out.append(_format_pair_row(train_rows[i], eval_rows[j], "ast_equal"))
    for i, j, score in emb_pairs:
        tag = "emb_strong" if score >= args.sim_strong else "emb_borderline"
        rows_out.append(_format_pair_row(train_rows[i], eval_rows[j], tag, sim_score=score))

    with open(args.out_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows_out)


if __name__ == "__main__":
    main()
