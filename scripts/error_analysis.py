# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import argparse
import glob
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from tqdm import tqdm

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


DB_PATH = "./evaluation_data/mimic_iv.sqlite"
GROUND_TRUTH_PATH = "./evaluation_data/annotated.json"
PREDICTION_PATH = (
    "./text-to-sql/evaluation_results/Arctic-Text2SQL-R1-7B.Q4_K_S_evaluation/"
    "basic_2025-10-17-00-14-00/prediction.json"
)
OUTPUT_DIR = "./error_analysis_results"

FENCE_TAG_RE = re.compile(r"^[a-zA-Z0-9_-]+\s*\n", re.IGNORECASE)
SYNTAX_LEAF_CATEGORIES = (
    "syntax_hallucinated_column",
    "syntax_hallucinated_table",
    "syntax_malformed",
    "syntax_other",
)


def _advance_quoted(sql: str, pos: int, quote: str) -> int:
    """Return the index just past a quoted literal or identifier starting at ``pos``."""
    end_char = "]" if quote == "[" else quote
    length = len(sql)
    pos += 1
    while pos < length:
        if sql[pos] == end_char:
            if end_char != "]" and pos + 1 < length and sql[pos + 1] == end_char:
                pos += 2
                continue
            return pos + 1
        pos += 1
    return length


def _split_sql_statements(sql: str) -> list[str]:
    """Split SQL text on semicolons outside quotes and comments."""
    statements: list[str] = []
    start = 0
    pos = 0
    length = len(sql)
    has_code = False

    while pos < length:
        ch = sql[pos]
        if ch in ("'", '"', "`", "["):
            has_code = True
            pos = _advance_quoted(sql, pos, ch)
        elif ch == "-" and pos + 1 < length and sql[pos + 1] == "-":
            newline = sql.find("\n", pos + 2)
            pos = length if newline == -1 else newline + 1
        elif ch == "/" and pos + 1 < length and sql[pos + 1] == "*":
            close = sql.find("*/", pos + 2)
            if close == -1:
                has_code = True
                pos = length
            else:
                pos = close + 2
        elif ch == ";":
            chunk = sql[start:pos].strip()
            if chunk and has_code:
                statements.append(chunk)
            pos += 1
            start = pos
            has_code = False
        else:
            if not ch.isspace():
                has_code = True
            pos += 1

    tail = sql[start:].strip()
    if tail and has_code:
        statements.append(tail)
    return statements


class ErrorAnalyzer:
    def __init__(self, db_path: str, ground_truth_path: str, prediction_path: str) -> None:
        self.db_path = db_path
        self.ground_truth_path = ground_truth_path
        self.prediction_path = prediction_path
        self.output_dir = OUTPUT_DIR

        self.ground_truth: dict[str, dict[str, Any]] = {}
        self.predictions: dict[str, str] = {}
        self.errors: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.statistics: dict[str, int] = defaultdict(int)

        if not self._validate_config():
            raise FileNotFoundError("Required files are missing. Please check paths.")

        try:
            self.conn = sqlite3.connect(db_path)
            self.conn.execute("PRAGMA busy_timeout = 30000")
            self.cursor = self.conn.cursor()
        except sqlite3.Error as exc:
            raise ConnectionError(f"Failed to connect to database: {exc}") from exc

    def _validate_config(self) -> bool:
        required_files = {
            "Database": self.db_path,
            "Ground Truth": self.ground_truth_path,
            "Predictions": self.prediction_path,
        }

        missing = [f"{name}: {path}" for name, path in required_files.items() if not os.path.exists(path)]
        if missing:
            print("ERROR: Missing required files:")
            for item in missing:
                print(f"  - {item}")
            return False
        return True

    def load_data(self) -> None:
        try:
            with open(self.ground_truth_path, encoding="utf-8") as handle:
                data = json.load(handle)
                for item in data:
                    query_id = item.get("id")
                    query = item.get("query")
                    question = item.get("question")
                    if query_id and query and query != "null":
                        self.ground_truth[query_id] = {
                            "query": query,
                            "question": question,
                        }
        except (OSError, json.JSONDecodeError, UnicodeError, TypeError) as exc:
            print(f"Error loading ground truth: {exc}")
            return

        try:
            with open(self.prediction_path, encoding="utf-8") as handle:
                self.predictions = json.load(handle)
        except (OSError, json.JSONDecodeError, UnicodeError, TypeError) as exc:
            print(f"Error loading predictions: {exc}")
            return

        print(f"Loaded {len(self.ground_truth)} ground truth queries")
        print(f"Loaded {len(self.predictions)} predictions")

        matching = sum(1 for qid in self.predictions if qid in self.ground_truth)
        extra = len(self.predictions) - matching
        missing = sum(1 for qid in self.ground_truth if qid not in self.predictions)

        if extra > 0:
            print(f"    Note: {extra} predictions have no matching ground truth (will be skipped)")
        if missing > 0:
            print(f"   Warning: {missing} ground truth queries have no predictions!")
        if matching == len(self.ground_truth):
            print("  All ground truth queries have predictions")

    def _recover_transaction(self) -> None:
        if self.conn.in_transaction:
            self.conn.rollback()

    def _execute_query_safely(self, query: str) -> list[tuple[Any, ...]]:
        """Run ground truth and return the last statement's rows.

        Earlier statements run as well. Any of them failing raises ``sqlite3.Error``.
        This connection sets only a lock wait (``busy_timeout``). It does not set a
        query timeout, and this method does not return None.
        """
        statements = _split_sql_statements(query)
        if not statements:
            raise sqlite3.Error("empty query")

        try:
            for stmt in statements[:-1]:
                cur = self.cursor.execute(stmt)
                for _ in cur:
                    pass

            return self.cursor.execute(statements[-1]).fetchall()
        except (sqlite3.Error, TypeError, ValueError, MemoryError):
            self._recover_transaction()
            raise

    def _prefix_failed(self, statements: list[str]) -> bool:
        """True when a statement before the answer is rejected by SQLite.

        Only the last statement is the answer. A prefix that fails is still a failed
        answer, so the caller records ``execution_error`` instead of skipping it.
        """
        for stmt in statements:
            try:
                cur = self.cursor.execute(stmt)
                for _ in cur:
                    pass
            except sqlite3.Error:
                self._recover_transaction()
                return True
        return False

    def _compare_results(
        self,
        pred_result: list[tuple[Any, ...]] | None,
        gt_result: list[tuple[Any, ...]] | None,
    ) -> bool:
        if pred_result is None or gt_result is None:
            return False

        if len(pred_result) != len(gt_result):
            return False

        if pred_result == gt_result:
            return True

        try:
            # Same rows, including repeats. Order still does not count: a query
            # with no outer ORDER BY does not promise one.
            return Counter(map(tuple, pred_result)) == Counter(map(tuple, gt_result))
        except (TypeError, ValueError):
            return False

    def _clean_sql_prediction(self, prediction: str) -> str:
        prediction = prediction.strip()
        if "```" in prediction:
            parts = prediction.split("```")
            for idx, raw_part in enumerate(parts):
                if idx % 2 == 1:
                    cleaned = FENCE_TAG_RE.sub("", raw_part.lstrip()).strip()
                    if cleaned.lower().startswith("sql "):
                        cleaned = cleaned[4:].strip()
                    return cleaned
        return prediction

    @staticmethod
    def _classify_sqlite_error(exc: sqlite3.Error) -> tuple[str, str]:
        error_str = str(exc).lower()
        if "no such column" in error_str:
            return "syntax_hallucinated_column", "syntax_error_hallucinated_column"
        if "no such table" in error_str:
            return "syntax_hallucinated_table", "syntax_error_hallucinated_table"
        if "syntax error" in error_str or "near" in error_str:
            return "syntax_malformed", "syntax_error_malformed"
        return "syntax_other", "syntax_error_other"

    def _categorize_error(
        self,
        query_id: str,
        prediction: str,
        ground_truth_query: str,
        question: str,
    ) -> str:
        del query_id, question
        if not prediction or prediction.strip() == "":
            self.statistics["no_output"] += 1
            return "no_output"

        if "ERROR" in prediction.upper():
            self.statistics["error_message"] += 1
            return "error_message"

        cleaned = self._clean_sql_prediction(prediction)
        statements = _split_sql_statements(cleaned)
        if len(cleaned) > 10000 or not statements:
            stat_key = "query_too_long" if len(cleaned) > 10000 else "no_output"
            self.statistics[stat_key] += 1
            return stat_key

        try:
            if self._prefix_failed(statements[:-1]):
                stat_key = "execution_error"
                category = "execution_error"
            else:
                try:
                    pred_result = self.cursor.execute(statements[-1]).fetchall()
                except sqlite3.Error as exc:
                    self._recover_transaction()
                    stat_key, category = self._classify_sqlite_error(exc)
                else:
                    try:
                        gt_result = self._execute_query_safely(ground_truth_query)
                    except (sqlite3.Error, TypeError, ValueError, MemoryError):
                        stat_key = "execution_error"
                        category = "execution_error"
                    else:
                        category = (
                            "correct" if self._compare_results(pred_result, gt_result) else "semantic_error"
                        )
                        stat_key = category
        except (TypeError, ValueError, MemoryError):
            self._recover_transaction()
            stat_key = "execution_error"
            category = "execution_error"
        self.statistics[stat_key] += 1
        return category

    def analyze(self) -> None:
        """Categorize all predictions that have matching ground-truth entries."""
        print("\nAnalyzing predictions...")

        valid_predictions = {qid: pred for qid, pred in self.predictions.items() if qid in self.ground_truth}

        total_predictions = len(valid_predictions)
        if total_predictions == 0:
            print("WARNING: No matching predictions found in ground truth!")
            return

        print(f"Found {total_predictions} predictions with matching ground truth")
        if len(self.predictions) > total_predictions:
            skipped = len(self.predictions) - total_predictions
            print(f"Skipping {skipped} predictions without ground truth")

        processed = 0
        iterator = (
            tqdm(valid_predictions.items(), desc="Analyzing", total=total_predictions)
            if TQDM_AVAILABLE
            else valid_predictions.items()
        )

        for query_id, prediction in iterator:
            ground_truth_item = self.ground_truth[query_id]
            ground_truth_query = ground_truth_item["query"]
            question = ground_truth_item.get("question", "")

            error_category = self._categorize_error(query_id, prediction, ground_truth_query, question)

            self.errors[error_category].append(
                {
                    "query_id": query_id,
                    "question": question,
                    "prediction": prediction[:200],
                    "ground_truth": ground_truth_query[:200],
                    "full_prediction": prediction,
                    "full_ground_truth": ground_truth_query,
                }
            )

            if not TQDM_AVAILABLE:
                processed += 1
                if processed % 100 == 0:
                    print(f"  Processed {processed}/{total_predictions}")

        print(f"\nAnalysis complete. Processed {total_predictions} predictions.")

    def syntax_error_total(self) -> int:
        return sum(self.statistics.get(cat, 0) for cat in SYNTAX_LEAF_CATEGORIES)

    def generate_report(self) -> str:
        report = [
            "=" * 80,
            "ERROR ANALYSIS REPORT - NL-to-SQL TRANSLATION",
            "=" * 80,
            "",
            "SUMMARY STATISTICS",
            "-" * 80,
        ]

        total = sum(self.statistics.values())
        for category in sorted(self.statistics.keys()):
            count = self.statistics[category]
            percentage = (count / total * 100) if total > 0 else 0.0
            report.append(f"{category:.<50} {count:>5} ({percentage:>5.1f}%)")

        report.extend(["", "-" * 80, "", "DETAILED ERROR BREAKDOWN", "-" * 80, ""])

        syntax_errors = self.syntax_error_total()
        semantic_errors = self.statistics.get("semantic_error", 0)
        no_output = self.statistics.get("no_output", 0) + self.statistics.get("error_message", 0)
        correct = self.statistics.get("correct", 0)
        execution_errors = self.statistics.get("execution_error", 0) + self.statistics.get(
            "query_too_long", 0
        )

        denom = max(total, 1)
        report.append(f"Correct predictions:            {correct:>5} ({correct / denom * 100:>5.1f}%)")
        report.append(
            f"Syntax errors:                  {syntax_errors:>5} ({syntax_errors / denom * 100:>5.1f}%)"
        )
        report.append(
            f"  - Hallucinated columns:       {self.statistics.get('syntax_hallucinated_column', 0):>5}"
        )
        report.append(
            f"  - Hallucinated tables:        {self.statistics.get('syntax_hallucinated_table', 0):>5}"
        )
        report.append(f"  - Malformed SQL:              {self.statistics.get('syntax_malformed', 0):>5}")
        report.append(f"  - Other syntax errors:        {self.statistics.get('syntax_other', 0):>5}")
        report.append(
            f"Semantic errors:                {semantic_errors:>5} ({semantic_errors / denom * 100:>5.1f}%)"
        )
        report.append(f"No output/Error messages:       {no_output:>5} ({no_output / denom * 100:>5.1f}%)")
        report.append(
            f"Execution errors:               {execution_errors:>5} ({execution_errors / denom * 100:>5.1f}%)"
        )
        report.append(f"  - Query too long:             {self.statistics.get('query_too_long', 0):>5}")
        report.extend(["", "EXAMPLE ERRORS BY CATEGORY", "-" * 80, ""])

        for category in sorted(self.errors.keys()):
            errors = self.errors[category]
            if errors:
                report.append(f"\n{category.upper()} ({len(errors)} examples)")
                report.append("-" * 80)

                for idx, error in enumerate(errors[:3]):
                    report.append(f"\nExample {idx + 1}:")
                    report.append(f"  ID: {error['query_id']}")
                    report.append(f"  Question: {error['question'][:100]}...")
                    report.append(f"  Prediction: {error['prediction']}")
                    report.append(f"  Ground Truth: {error['ground_truth']}")

                if len(errors) > 3:
                    report.append(f"\n... and {len(errors) - 3} more examples of this error type")

        return "\n".join(report)

    def save_report(self, filename: str | None = None) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        if filename is None:
            pred_name = Path(self.prediction_path).stem
            filename = f"error_analysis_{pred_name}.txt"

        filepath = os.path.join(self.output_dir, filename)
        report = self.generate_report()
        with open(filepath, "w", encoding="utf-8") as handle:
            handle.write(report)

        print(f"\nReport saved to: {filepath}")
        try:
            print("\n" + report)
        except UnicodeEncodeError:
            print("\n" + report.encode("ascii", "replace").decode("ascii"))

    def save_detailed_json(self, filename: str | None = None) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        if filename is None:
            pred_name = Path(self.prediction_path).stem
            filename = f"error_details_{pred_name}.json"

        filepath = os.path.join(self.output_dir, filename)
        output_data = {
            "statistics": dict(self.statistics),
            "syntax_errors_total": self.syntax_error_total(),
            "errors_by_category": dict(self.errors),
        }

        with open(filepath, "w", encoding="utf-8") as handle:
            json.dump(output_data, handle, indent=2, ensure_ascii=False)

        print(f"Detailed JSON saved to: {filepath}")

    def close(self) -> None:
        self.conn.close()


def analyze_all_results(db_path: str, ground_truth_path: str, base_dir: str, save_local: bool = True) -> None:
    print("=" * 80)
    print("BATCH ANALYSIS MODE - Analyzing all prediction files")
    print("=" * 80)

    prediction_files: list[str] = []
    cleaned_files = glob.glob(f"{base_dir}/**/prediction*_cleaned.json", recursive=True)
    cleaned_index: dict[tuple[str, str], str] = {}
    for cleaned_file in cleaned_files:
        directory = os.path.dirname(cleaned_file)
        name = os.path.basename(cleaned_file)
        raw_equivalent = name.replace("_cleaned", "") if name.endswith("_cleaned.json") else name
        cleaned_index[(directory, raw_equivalent)] = cleaned_file

    for regular_file in glob.glob(f"{base_dir}/**/prediction_*.json", recursive=True):
        name = os.path.basename(regular_file)
        if name.endswith("_cleaned.json"):
            continue
        directory = os.path.dirname(regular_file)
        if (directory, name) in cleaned_index:
            continue
        prediction_files.append(regular_file)

    prediction_files.extend(cleaned_files)
    prediction_files = sorted(set(prediction_files))

    if not prediction_files:
        print(f"No prediction files found in {base_dir}")
        print("Looking for patterns: prediction*_cleaned.json or prediction_*.json")
        return

    print(f"\nFound {len(prediction_files)} prediction file(s) to analyze:")
    for idx, pf in enumerate(prediction_files, 1):
        print(f"  {idx:3d}. {os.path.relpath(pf, base_dir)}")
    print()

    results_summary: list[dict[str, Any]] = []
    success_count = 0

    for idx, pred_file in enumerate(prediction_files, 1):
        pred_dir = os.path.dirname(pred_file)
        rel_path = os.path.relpath(pred_file, base_dir)

        print(f"\n{'=' * 80}")
        print(f"[{idx}/{len(prediction_files)}] {rel_path}")
        print(f"{'=' * 80}")

        try:
            analyzer = ErrorAnalyzer(db_path, ground_truth_path, pred_file)
            if save_local:
                analyzer.output_dir = pred_dir

            analyzer.load_data()
            analyzer.analyze()

            if save_local:
                analyzer.save_report(filename="error_analysis.txt")
                analyzer.save_detailed_json(filename="error_details.json")
            else:
                analyzer.save_report()
                analyzer.save_detailed_json()

            analyzer.close()

            total = sum(analyzer.statistics.values())
            correct = analyzer.statistics.get("correct", 0)
            accuracy = (correct / total * 100) if total > 0 else 0.0

            results_summary.append(
                {
                    "file": rel_path,
                    "total": total,
                    "correct": correct,
                    "accuracy": accuracy,
                    "statistics": dict(analyzer.statistics),
                }
            )

            success_count += 1
            print(f"\nAnalysis complete - Accuracy: {accuracy:.2f}% ({correct}/{total})")
        except (OSError, sqlite3.Error, json.JSONDecodeError, ValueError, TypeError, RuntimeError) as exc:
            print(f"\nFailed: {exc}")
            results_summary.append({"file": rel_path, "error": str(exc)})

    summary_dir = base_dir if save_local else OUTPUT_DIR
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "batch_analysis_summary.json")

    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(results_summary, handle, indent=2, ensure_ascii=False)

    print(f"Summary saved to: {summary_path}\n")
    print(f"{'File':<80} {'Accuracy':>10} {'Correct':>8} {'Total':>8}")
    print("-" * 110)
    for result in results_summary:
        file_str = str(result["file"])[:78]
        if "error" in result:
            print(f"{file_str:<80} {'ERROR':>10}")
        else:
            print(f"{file_str:<80} {result['accuracy']:>9.2f}% {result['correct']:>8} {result['total']:>8}")

    print(f"\nSuccessfully analyzed: {success_count}/{len(prediction_files)} files")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze NL-to-SQL prediction errors and categorize them")
    parser.add_argument("--db", default=DB_PATH, help=f"Path to SQLite database (default: {DB_PATH})")
    parser.add_argument(
        "--ground-truth",
        default=GROUND_TRUTH_PATH,
        help=f"Path to ground truth JSON file (default: {GROUND_TRUTH_PATH})",
    )
    parser.add_argument(
        "--predictions",
        default=PREDICTION_PATH,
        help=f"Path to predictions JSON file (default: {PREDICTION_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help=f"Output directory for results (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--analyze-all",
        action="store_true",
        help="Analyze all prediction files in the base directory",
    )
    parser.add_argument(
        "--base-dir",
        default="./text-to-sql/evaluation_results",
        help="Base directory to search for prediction files (used with --analyze-all)",
    )
    parser.add_argument(
        "--save-local",
        action="store_true",
        default=True,
        help="Save error reports in same directory as predictions (default: True)",
    )
    parser.add_argument(
        "--save-central",
        action="store_true",
        help="Save all reports in central output directory instead of locally",
    )

    args = parser.parse_args()
    save_local = not args.save_central if args.save_central else args.save_local

    try:
        if args.analyze_all:
            analyze_all_results(args.db, args.ground_truth, args.base_dir, save_local=save_local)
        else:
            analyzer = ErrorAnalyzer(args.db, args.ground_truth, args.predictions)
            analyzer.output_dir = args.output_dir
            analyzer.load_data()
            analyzer.analyze()
            analyzer.save_report()
            analyzer.save_detailed_json()
            analyzer.close()
        return 0
    except (FileNotFoundError, ConnectionError) as exc:
        print(f"\n{exc}")
        return 1
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
