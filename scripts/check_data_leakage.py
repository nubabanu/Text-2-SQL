import argparse
import json
import jsonlines
import re
import sys
import csv
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


try:
    import sqlglot
    from sqlglot.expressions import Expression
except Exception:
    sqlglot = None
    Expression = None

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
except Exception:
    SentenceTransformer = None
    np = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer = None
    cosine_similarity = None


def load_finetune_jsonl(path: Path) -> List[Dict[str, Any]]:
    data = []
    with jsonlines.open(path, "r") as reader:
        for obj in reader:
            data.append(obj)
    return data


def load_eval_json(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    
    if isinstance(raw, dict) and "data" in raw:
        return raw["data"]
    if isinstance(raw, list):
        return raw
    raise ValueError("Unsupported eval JSON format")


def get_question(d: Dict[str, Any]) -> Optional[str]:
    if "text" in d:
        text = d["text"]
        # Find question
        q_start = text.find("### Question:\n")
        if q_start != -1:
            q_start += len("### Question:\n")
            q_end = text.find("\n\n### SQL:\n", q_start)
            if q_end != -1:
                return text[q_start:q_end].strip()
    for k in ["question", "question_text", "query_text", "nlq"]:
        if k in d and isinstance(d[k], str):
            return d[k]
    return None


def get_sql(d: Dict[str, Any]) -> Optional[str]:
    if "text" in d:
        text = d["text"]
        sql_start = text.find("### SQL:\n")
        if sql_start != -1:
            sql_start += len("### SQL:\n")
            return text[sql_start:].strip()
    for k in ["sql", "query", "sql_query", "gold_sql"]:
        if k in d and isinstance(d[k], str):
            return d[k]
    return None


def get_id(d: Dict[str, Any], fallback_prefix: str) -> str:
    for k in ["id", "uid", "qid", "uuid"]:
        if k in d and isinstance(d[k], (str, int)):
            return str(d[k])
    h = hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return f"{fallback_prefix}_{h}"


WS_RE = re.compile(r"\s+")
NUM_RE = re.compile(r"(\b\d+(\.\d+)?\b)")
DATE_RE = re.compile(
    r"('\d{4}-\d{2}-\d{2}( \d{2}:\d{2}:\d{2})?'|\"\d{4}-\d{2}-\d{2}( \d{2}:\d{2}:\d{2})?\")"
)
STR_RE = re.compile(r"('([^']|\\')*'|\"([^\"]|\\\")*\")")


def normalize_text(s: Optional[str]) -> str:
    if not s:
        return ""
    s = s.lower()
    s = WS_RE.sub(" ", s).strip()
    return s


def normalize_sql_simple(sql: Optional[str]) -> str:
    if not sql:
        return ""
    s = sql.lower()
    s = s.replace("`", "").replace("[", "").replace("]", "")
    s = DATE_RE.sub("<DATE>", s)
    s = STR_RE.sub("<STR>", s)
    s = NUM_RE.sub("<NUM>", s)
    s = WS_RE.sub(" ", s).strip()
    return s


def canonicalize_sql_ast(sql: str) -> Optional[str]:
   
    if not sqlglot:
        return None
    try:
        expr: Expression = sqlglot.parse_one(sql, read="sqlite")
        return expr.sql(dialect="sqlite", pretty=False)
    except Exception:
        return None


def extract_tables_with_sqlglot(sql: str) -> List[str]:
    if not sqlglot:
        return []
    try:
        expr: Expression = sqlglot.parse_one(sql, read="sqlite")
        return sorted({t.sql() for t in expr.find_all(sqlglot.expressions.Table)})
    except Exception:
        return []


def cosine_topk(matrixA, matrixB, topk=3) -> Tuple[np.ndarray, np.ndarray]:
   
    sims = matrixA @ matrixB.T
    idx = np.argpartition(-sims, kth=min(topk, sims.shape[1]-1), axis=1)[:, :topk]
    sorted_idx = np.take_along_axis(idx, np.argsort(-np.take_along_axis(sims, idx, axis=1)), axis=1)
    sorted_sims = np.take_along_axis(sims, sorted_idx, axis=1)
    return sorted_idx, sorted_sims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train_data/finetune_data.jsonl", type=str)
    ap.add_argument("--eval", default="evaluation_data/annotated.json", type=str)
    ap.add_argument("--out_csv", default="leakage_report.csv", type=str)
    ap.add_argument("--emb", default="all-MiniLM-L6-v2", type=str,
                    help="SentenceTransformer model. Set to '' to disable embeddings.")
    ap.add_argument("--topk", default=3, type=int)
    ap.add_argument("--sim_strong", default=0.90, type=float)
    ap.add_argument("--sim_borderline", default=0.85, type=float)
    args = ap.parse_args()

    train_path = Path(args.train)
    eval_path = Path(args.eval)
    if not train_path.exists() or not eval_path.exists():
        print(f"Missing paths: {train_path} or {eval_path}", file=sys.stderr)
        sys.exit(1)

    train = load_finetune_jsonl(train_path)
    evald = load_eval_json(eval_path)

    train_rows = []
    for d in train:
        q = get_question(d)
        s = get_sql(d)
        if not q and not s:
            continue
        train_rows.append({
            "id": get_id(d, "train"),
            "question": q or "",
            "sql": s or "",
        })

    eval_rows = []
    for d in evald:
        q = get_question(d)
        s = get_sql(d)
        if not q and not s:
            continue
        eval_rows.append({
            "id": get_id(d, "eval"),
            "question": q or "",
            "sql": s or "",
        })

    for row in train_rows:
        row["q_norm"] = normalize_text(row["question"])
        row["sql_norm"] = normalize_sql_simple(row["sql"])
        row["sql_ast"] = canonicalize_sql_ast(row["sql"])
        row["tables"] = extract_tables_with_sqlglot(row["sql"])
        row["q_hash"] = hashlib.sha256(row["q_norm"].encode("utf-8")).hexdigest()
        row["sql_hash"] = hashlib.sha256(row["sql_norm"].encode("utf-8")).hexdigest()

    for row in eval_rows:
        row["q_norm"] = normalize_text(row["question"])
        row["sql_norm"] = normalize_sql_simple(row["sql"])
        row["sql_ast"] = canonicalize_sql_ast(row["sql"])
        row["tables"] = extract_tables_with_sqlglot(row["sql"])
        row["q_hash"] = hashlib.sha256(row["q_norm"].encode("utf-8")).hexdigest()
        row["sql_hash"] = hashlib.sha256(row["sql_norm"].encode("utf-8")).hexdigest()

    train_qhash_index = {}
    train_sqlhash_index = {}
    for i, r in enumerate(train_rows):
        train_qhash_index.setdefault(r["q_hash"], []).append(i)
        train_sqlhash_index.setdefault(r["sql_hash"], []).append(i)

    exact_q_pairs = []
    exact_sql_pairs = []
    for j, r in enumerate(eval_rows):
        if r["q_hash"] in train_qhash_index:
            for i in train_qhash_index[r["q_hash"]]:
                exact_q_pairs.append((i, j))
        if r["sql_hash"] in train_sqlhash_index:
            for i in train_sqlhash_index[r["sql_hash"]]:
                exact_sql_pairs.append((i, j))

    ast_pairs = []
    if sqlglot:
        ast_index = {}
        for i, r in enumerate(train_rows):
            if r["sql_ast"]:
                ast_index.setdefault(r["sql_ast"], []).append(i)
        for j, r in enumerate(eval_rows):
            if r["sql_ast"] and r["sql_ast"] in ast_index:
                for i in ast_index[r["sql_ast"]]:
                    ast_pairs.append((i, j))

    emb_pairs = []  
    if args.emb and SentenceTransformer and np is not None:
        model = SentenceTransformer(args.emb)
        train_q_vecs = model.encode([r["q_norm"] for r in train_rows], normalize_embeddings=True, show_progress_bar=True)
        eval_q_vecs = model.encode([r["q_norm"] for r in eval_rows], normalize_embeddings=True, show_progress_bar=True)

        idxs, sims = cosine_topk(np.asarray(eval_q_vecs), np.asarray(train_q_vecs), topk=args.topk)
        for j in range(len(eval_rows)):
            for rank in range(args.topk):
                i = int(idxs[j, rank])
                score = float(sims[j, rank])
                if score >= args.sim_borderline:
                    emb_pairs.append((i, j, score))
    else:
        if TfidfVectorizer and cosine_similarity:
            texts = [r["q_norm"] for r in train_rows] + [r["q_norm"] for r in eval_rows]
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit_transform(texts)
            train_vec, eval_vec = vec[:len(train_rows)], vec[len(train_rows):]
            sims = cosine_similarity(eval_vec, train_vec)
            for j in range(len(eval_rows)):
                top_idx = sims[j].argsort()[::-1][:args.topk]
                for i in top_idx:
                    score = float(sims[j, i])
                    if score >= (args.sim_borderline - 0.05):  
                        emb_pairs.append((i, j, score))

    def jaccard(a: List[str], b: List[str]) -> float:
        sa, sb = set(a), set(b)
        if not sa and not sb:
            return 0.0
        return len(sa & sb) / max(1, len(sa | sb))

    eval_flagged = set()
    rows_out = []

    def add_pair(i, j, tag, sim_score=None):
        tr, ev = train_rows[i], eval_rows[j]
        rows_out.append({
            "tag": tag,
            "train_id": tr["id"],
            "eval_id": ev["id"],
            "q_sim": f"{sim_score:.4f}" if sim_score is not None else "",
            "exact_q": str(int(tr["q_hash"] == ev["q_hash"])),
            "exact_sql_norm": str(int(tr["sql_hash"] == ev["sql_hash"])),
            "ast_equal": str(int(bool(tr["sql_ast"]) and tr["sql_ast"] == ev["sql_ast"])),
            "table_jaccard": f"{jaccard(tr['tables'], ev['tables']):.4f}",
            "train_question": tr["question"],
            "eval_question": ev["question"],
            "train_sql": tr["sql"],
            "eval_sql": ev["sql"],
        })
        eval_flagged.add(j)

    for (i, j) in exact_q_pairs:
        add_pair(i, j, "exact_question")

    for (i, j) in exact_sql_pairs:
        add_pair(i, j, "exact_sql")

    for (i, j) in ast_pairs:
        add_pair(i, j, "ast_equal")

    strong_count = 0
    border_count = 0
    for (i, j, score) in emb_pairs:
        tag = "emb_strong" if score >= args.sim_strong else "emb_borderline"
        add_pair(i, j, tag, sim_score=score)
        if score >= args.sim_strong:
            strong_count += 1
        else:
            border_count += 1

    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()) if rows_out else
                           ["tag","train_id","eval_id","q_sim","exact_q","exact_sql_norm","ast_equal","table_jaccard","train_question","eval_question","train_sql","eval_sql"])
        w.writeheader()
        for r in rows_out:
            w.writerow(r)



if __name__ == "__main__":
    main()