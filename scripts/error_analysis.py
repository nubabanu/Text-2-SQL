import json
import sqlite3
import re
import os
import signal
import argparse
import glob
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

try:
    import sqlparse
    SQLPARSE_AVAILABLE = True
except ImportError:
    SQLPARSE_AVAILABLE = False
    print("Warning: sqlparse not available. Using fallback regex-based parsing.")

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


DB_PATH = "./evaluation_data/mimic_iv.sqlite"
GROUND_TRUTH_PATH = "./evaluation_data/annotated.json"
PREDICTION_PATH = "./text-to-sql/evaluation_results/Arctic-Text2SQL-R1-7B.Q4_K_S_evaluation/basic_2025-10-17-00-14-00/prediction.json"  
OUTPUT_DIR = "./error_analysis_results"


class ErrorAnalyzer:
    
    def __init__(self, db_path: str, ground_truth_path: str, prediction_path: str):
        self.db_path = db_path
        self.ground_truth_path = ground_truth_path
        self.prediction_path = prediction_path
        self.output_dir = OUTPUT_DIR  
        
        self.ground_truth = {}
        self.predictions = {}
        self.errors = defaultdict(list)
        self.statistics = defaultdict(int)
        
        if not self._validate_config():
            raise FileNotFoundError("Required files are missing. Please check paths.")
        
        try:
            self.conn = sqlite3.connect(db_path)
            self.conn.execute("PRAGMA busy_timeout = 30000")  
            self.cursor = self.conn.cursor()
        except sqlite3.Error as e:
            raise ConnectionError(f"Failed to connect to database: {e}")
        
        self.valid_tables = self._get_all_tables()
        self.valid_columns = self._get_all_columns()
    
    def _validate_config(self) -> bool:
        required_files = {
            "Database": self.db_path,
            "Ground Truth": self.ground_truth_path,
            "Predictions": self.prediction_path
        }
        
        missing = []
        for name, path in required_files.items():
            if not os.path.exists(path):
                missing.append(f"{name}: {path}")
        
        if missing:
            print("ERROR: Missing required files:")
            for item in missing:
                print(f"  - {item}")
            return False
        return True
    
    def _get_all_tables(self) -> set:
        self.cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table';"
        )
        return {row[0].lower() for row in self.cursor.fetchall()}
    
    def _get_all_columns(self) -> Dict[str, set]:

        columns_by_table = defaultdict(set)
        for table_name in self.valid_tables:
            try:
                self.cursor.execute(f"PRAGMA table_info({table_name});")
                columns = {row[1].lower() for row in self.cursor.fetchall()}
                columns_by_table[table_name] = columns
            except sqlite3.Error:
                pass
        return columns_by_table
    
    def load_data(self) -> None:
   
        try:
            with open(self.ground_truth_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data:
                    query_id = item.get("id")
                    query = item.get("query")
                    question = item.get("question")
                    if query_id and query and query != 'null':
                        self.ground_truth[query_id] = {
                            "query": query,
                            "question": question
                        }
        except Exception as e:
            print(f"Error loading ground truth: {e}")
            return
        
        try:
            with open(self.prediction_path, 'r', encoding='utf-8') as f:
                self.predictions = json.load(f)
        except Exception as e:
            print(f"Error loading predictions: {e}")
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
            print(f"  All ground truth queries have predictions")
    
    def _extract_tables_from_query(self, query: str) -> set:
        if SQLPARSE_AVAILABLE:
            return self._extract_tables_sqlparse(query)
        else:
            return self._extract_tables_regex(query)
    
    def _extract_tables_sqlparse(self, query: str) -> set:
        try:
            parsed = sqlparse.parse(query)
            tables = set()
            
            for statement in parsed:
                for token in statement.tokens:
                    if isinstance(token, sqlparse.sql.Identifier):
                        tables.add(token.get_real_name().lower())
                    elif token.ttype is None:
                        self._extract_from_token(token, tables)
            
            return tables
        except Exception:
            return self._extract_tables_regex(query)
    
    def _extract_from_token(self, token, tables: set):
        if hasattr(token, 'tokens'):
            for subtoken in token.tokens:
                if isinstance(subtoken, sqlparse.sql.Identifier):
                    tables.add(subtoken.get_real_name().lower())
                elif subtoken.ttype is None:
                    self._extract_from_token(subtoken, tables)
    
    def _extract_tables_regex(self, query: str) -> set:
        tables = set()
        patterns = [
            r'FROM\s+(\w+)(?:\s+(?:AS\s+)?(\w+))?',
            r'JOIN\s+(\w+)(?:\s+(?:AS\s+)?(\w+))?',
            r'INTO\s+(\w+)',
            r'UPDATE\s+(\w+)',
        ]
        
        query_upper = query.upper()
        for pattern in patterns:
            matches = re.findall(pattern, query_upper, re.IGNORECASE)
            for match in matches:
                table_name = match[0] if isinstance(match, tuple) else match
                if table_name:
                    tables.add(table_name.lower())
        
        return tables
    
    def _extract_columns_from_query(self, query: str) -> set:
        columns = set()
        
        patterns = [
            r'SELECT\s+(.*?)\s+FROM',
            r'WHERE\s+(?:[\w.]+\.)?(\w+)\s*[=<>!]',
            r'GROUP\s+BY\s+([\w.,\s]+)',
            r'ORDER\s+BY\s+([\w.,\s]+)',
            r'ON\s+(?:[\w.]+\.)?(\w+)\s*=',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, query, re.IGNORECASE | re.DOTALL)
            for match in matches:
                parts = match.split(',')
                for part in parts:
                    if '.' in part:
                        part = part.split('.')[-1]
                    col = re.sub(r'[()]', '', part.strip()).split()[-1]
                    if col and col.lower() not in ['from', 'where', 'by', 'as', 'on', 'and', 'or', '*', 'distinct']:
                        columns.add(col.lower())
        
        return columns
    
    def _execute_query_safely(self, query: str, timeout: int = 10) -> Optional[List[Tuple]]:
        try:
            query = query.strip()

            statements = [s.strip() for s in query.split(';') if s.strip()]
            
            if len(statements) == 0:
                return None
            
            final_statement = statements[-1]
            

            if len(statements) > 1:

                for stmt in statements[:-1]:
                    try:
                        self.cursor.execute(stmt)
                    except sqlite3.Error:
                        pass
            
            result = self.cursor.execute(final_statement).fetchall()
            return result
            
        except sqlite3.Error as e:
            return None
        except Exception as e:
            return None
    
    def _compare_results(self, pred_result: List[Tuple], gt_result: List[Tuple]) -> bool:
        if pred_result is None or gt_result is None:
            return False
        
        if len(pred_result) != len(gt_result):
            return False
        
        if pred_result == gt_result:
            return True
        
        try:
            pred_set = set(map(tuple, pred_result))
            gt_set = set(map(tuple, gt_result))
            return pred_set == gt_set
        except (TypeError, ValueError):
            return False
    
    def _clean_sql_prediction(self, prediction: str) -> str:
        prediction = prediction.strip()
        
        if '```' in prediction:
            parts = prediction.split('```')
            for i, part in enumerate(parts):
                if i % 2 == 1:  
                    part = part.strip()
                    if part.lower().startswith('sql'):
                        part = part[3:].strip()
                    return part
        
        return prediction
    
    def _categorize_error(self, query_id: str, prediction: str, 
                         ground_truth_query: str, question: str) -> str:
        
        if not prediction or prediction.strip() == "":
            self.statistics['no_output'] += 1
            return "no_output"
        
        if "ERROR" in prediction.upper():
            self.statistics['error_message'] += 1
            return "error_message"
        
        prediction = self._clean_sql_prediction(prediction)
        
        if len(prediction) > 10000: 
            self.statistics['query_too_long'] += 1
            return "query_too_long"
 
        syntax_valid = False
        syntax_error = None
        
        try:
            query_clean = prediction.strip()
            statements = [s.strip() for s in query_clean.split(';') if s.strip()]
            
            if len(statements) == 0:
                self.statistics['no_output'] += 1
                return "no_output"
            
        
            if len(statements) > 1:
                for stmt in statements[:-1]:
                    try:
                        self.cursor.execute(stmt)
                    except sqlite3.Error:
                        pass
            
            final_statement = statements[-1]
            test_result = self.cursor.execute(final_statement).fetchall()
            syntax_valid = True
            
        except sqlite3.Error as e:
            error_str = str(e).lower()
            syntax_error = e
            self.statistics['syntax_error'] += 1
            
            if "no such column" in error_str:
                self.statistics['syntax_hallucinated_column'] += 1
                return "syntax_error_hallucinated_column"
            elif "no such table" in error_str:
                self.statistics['syntax_hallucinated_table'] += 1
                return "syntax_error_hallucinated_table"
            elif "syntax error" in error_str or "near" in error_str:
                self.statistics['syntax_malformed'] += 1
                return "syntax_error_malformed"
            else:
                self.statistics['syntax_other'] += 1
                return "syntax_error_other"

        try:
            pred_result = self._execute_query_safely(prediction, timeout=10)
            gt_result = self._execute_query_safely(ground_truth_query, timeout=10)
            
            if pred_result is None or gt_result is None:
                self.statistics['execution_timeout'] += 1
                return "execution_timeout"
            
            if self._compare_results(pred_result, gt_result):
                self.statistics['correct'] += 1
                return "correct"
            else:
                self.statistics['semantic_error'] += 1
                return "semantic_error"
        
        except sqlite3.Error as e:
            self.statistics['execution_error'] += 1
            return "execution_error"
    
    def analyze(self) -> None:
        """Run the error analysis."""
        print("\nAnalyzing predictions...")
        
        valid_predictions = {
            qid: pred for qid, pred in self.predictions.items() 
            if qid in self.ground_truth
        }
        
        total_predictions = len(valid_predictions)
        if total_predictions == 0:
            print("WARNING: No matching predictions found in ground truth!")
            return
        
        print(f"Found {total_predictions} predictions with matching ground truth")
        if len(self.predictions) > total_predictions:
            skipped = len(self.predictions) - total_predictions
            print(f"Skipping {skipped} predictions without ground truth")
        
        if TQDM_AVAILABLE:
            iterator = tqdm(valid_predictions.items(), desc="Analyzing", total=total_predictions)
        else:
            iterator = valid_predictions.items()
            processed = 0
        
        for query_id, prediction in iterator:
            ground_truth_item = self.ground_truth[query_id]
            ground_truth_query = ground_truth_item["query"]
            question = ground_truth_item.get("question", "")
            
            error_category = self._categorize_error(
                query_id, prediction, ground_truth_query, question
            )
            
            self.errors[error_category].append({
                "query_id": query_id,
                "question": question,
                "prediction": prediction[:200],  
                "ground_truth": ground_truth_query[:200],
                "full_prediction": prediction,
                "full_ground_truth": ground_truth_query
            })
            
            if not TQDM_AVAILABLE:
                processed += 1
                if processed % 100 == 0:
                    print(f"  Processed {processed}/{total_predictions}")
        
        print(f"\nAnalysis complete. Processed {total_predictions} predictions.")
    
    def generate_report(self) -> str:
        report = []
        report.append("=" * 80)
        report.append("ERROR ANALYSIS REPORT - NL-to-SQL TRANSLATION")
        report.append("=" * 80)
        report.append("")
        
        report.append("SUMMARY STATISTICS")
        report.append("-" * 80)
        
        total = sum(self.statistics.values())
        
        for category in sorted(self.statistics.keys()):
            count = self.statistics[category]
            percentage = (count / total * 100) if total > 0 else 0
            report.append(f"{category:.<50} {count:>5} ({percentage:>5.1f}%)")
        
        report.append("")
        report.append("-" * 80)
        
        report.append("")
        report.append("DETAILED ERROR BREAKDOWN")
        report.append("-" * 80)
        report.append("")
        
        syntax_errors = (self.statistics.get('syntax_error', 0) + 
                        self.statistics.get('syntax_hallucinated_column', 0) +
                        self.statistics.get('syntax_hallucinated_table', 0) +
                        self.statistics.get('syntax_malformed', 0) +
                        self.statistics.get('syntax_other', 0))
        
        semantic_errors = self.statistics.get('semantic_error', 0)
        no_output = self.statistics.get('no_output', 0) + self.statistics.get('error_message', 0)
        correct = self.statistics.get('correct', 0)
        execution_errors = (self.statistics.get('execution_error', 0) + 
                           self.statistics.get('execution_timeout', 0) +
                           self.statistics.get('query_too_long', 0))
        
        total = max(syntax_errors + semantic_errors + no_output + correct + execution_errors, 1)
        
        report.append(f"✓ Correct predictions:          {correct:>5} ({correct/total*100:>5.1f}%)")
        report.append(f"✗ Syntax errors:                {syntax_errors:>5} ({syntax_errors/total*100:>5.1f}%)")
        report.append(f"  - Hallucinated columns:       {self.statistics.get('syntax_hallucinated_column', 0):>5}")
        report.append(f"  - Hallucinated tables:        {self.statistics.get('syntax_hallucinated_table', 0):>5}")
        report.append(f"  - Malformed SQL:              {self.statistics.get('syntax_malformed', 0):>5}")
        report.append(f"  - Other syntax errors:        {self.statistics.get('syntax_other', 0):>5}")
        report.append(f"✗ Semantic errors:              {semantic_errors:>5} ({semantic_errors/total*100:>5.1f}%)")
        report.append(f"✗ No output/Error messages:     {no_output:>5} ({no_output/total*100:>5.1f}%)")
        report.append(f"✗ Execution errors:             {execution_errors:>5} ({execution_errors/total*100:>5.1f}%)")
        report.append(f"  - Timeout:                    {self.statistics.get('execution_timeout', 0):>5}")
        report.append(f"  - Query too long:             {self.statistics.get('query_too_long', 0):>5}")
        


        
        # Example errors for each category
        report.append("EXAMPLE ERRORS BY CATEGORY")
        report.append("-" * 80)
        report.append("")
        
        for category in sorted(self.errors.keys()):
            errors = self.errors[category]
            if errors:
                report.append(f"\n{category.upper()} ({len(errors)} examples)")
                report.append("-" * 80)
                
                # Show first 3 examples
                for i, error in enumerate(errors[:3]):
                    report.append(f"\nExample {i+1}:")
                    report.append(f"  ID: {error['query_id']}")
                    report.append(f"  Question: {error['question'][:100]}...")
                    report.append(f"  Prediction: {error['prediction']}")
                    report.append(f"  Ground Truth: {error['ground_truth']}")
                
                if len(errors) > 3:
                    report.append(f"\n... and {len(errors) - 3} more examples of this error type")
        
        return "\n".join(report)
    
    def save_report(self, filename: str = None) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        
        if filename is None:
            pred_name = Path(self.prediction_path).stem
            filename = f"error_analysis_{pred_name}.txt"
        
        filepath = os.path.join(self.output_dir, filename)
        
        report = self.generate_report()
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\nReport saved to: {filepath}")
        
        try:
            print("\n" + report)
        except UnicodeEncodeError:
            print("\n" + report.encode('ascii', 'replace').decode('ascii'))
    
    def save_detailed_json(self, filename: str = None) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        
        if filename is None:
            pred_name = Path(self.prediction_path).stem
            filename = f"error_details_{pred_name}.json"
        
        filepath = os.path.join(self.output_dir, filename)
        
        output_data = {
            "statistics": dict(self.statistics),
            "errors_by_category": {
                category: errors for category, errors in self.errors.items()
            }
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"Detailed JSON saved to: {filepath}")
    
    def close(self) -> None:
        self.conn.close()


def analyze_all_results(db_path: str, ground_truth_path: str, base_dir: str, save_local: bool = True) -> None:

    print("=" * 80)
    print("BATCH ANALYSIS MODE - Analyzing all prediction files")
    print("=" * 80)
    

    prediction_files = []

    cleaned_pattern = f"{base_dir}/**/prediction*_cleaned.json"
    regular_pattern = f"{base_dir}/**/prediction_*.json"

    cleaned_files = glob.glob(cleaned_pattern, recursive=True)
    cleaned_index = {}
    for cf in cleaned_files:
        d = os.path.dirname(cf)
        name = os.path.basename(cf)
        if name.endswith('_cleaned.json'):
            raw_equivalent = name.replace('_cleaned', '')
        else:
            raw_equivalent = name  
        cleaned_index[(d, raw_equivalent)] = cf

    regular_files = glob.glob(regular_pattern, recursive=True)
    for rf in regular_files:
        name = os.path.basename(rf)
        if name.endswith('_cleaned.json'):
            continue
        d = os.path.dirname(rf)
        if (d, name) in cleaned_index:
            continue
        prediction_files.append(rf)

    prediction_files.extend(cleaned_files)
    prediction_files = sorted(set(prediction_files))
    
    if not prediction_files:
        print(f"No prediction files found in {base_dir}")
        print("Looking for patterns: prediction*_cleaned.json or prediction_*.json")
        return
    
    print(f"\nFound {len(prediction_files)} prediction file(s) to analyze:")
    for i, pf in enumerate(prediction_files, 1):
        rel_path = os.path.relpath(pf, base_dir)
        print(f"  {i:3d}. {rel_path}")
    print()
    
    results_summary = []
    success_count = 0
    
    for i, pred_file in enumerate(prediction_files, 1):
        pred_dir = os.path.dirname(pred_file)
        pred_name = Path(pred_file).name
        rel_path = os.path.relpath(pred_file, base_dir)
        
        print(f"\n{'=' * 80}")
        print(f"[{i}/{len(prediction_files)}] {rel_path}")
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
            correct = analyzer.statistics.get('correct', 0)
            accuracy = (correct / total * 100) if total > 0 else 0
            
            results_summary.append({
                'file': rel_path,
                'total': total,
                'correct': correct,
                'accuracy': accuracy,
                'statistics': dict(analyzer.statistics)
            })
            
            success_count += 1
            print(f"\n✓ Analysis complete - Accuracy: {accuracy:.2f}% ({correct}/{total})")
            
        except Exception as e:
            print(f"\n✗ Failed: {e}")
            results_summary.append({
                'file': rel_path,
                'error': str(e)
            })
    
    print(f"\n{'=' * 80}")
    print("BATCH ANALYSIS SUMMARY")
    print(f"{'=' * 80}\n")
    
    summary_dir = base_dir if save_local else OUTPUT_DIR
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "batch_analysis_summary.json")
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(results_summary, f, indent=2, ensure_ascii=False)
    
    print(f"Summary saved to: {summary_path}\n")
    
    print(f"{'File':<80} {'Accuracy':>10} {'Correct':>8} {'Total':>8}")
    print("-" * 110)
    for result in results_summary:
        file_str = str(result['file'])[:78]  
        if 'error' in result:
            print(f"{file_str:<80} {'ERROR':>10}")
        else:
            print(f"{file_str:<80} {result['accuracy']:>9.2f}% {result['correct']:>8} {result['total']:>8}")
    
    print(f"\nSuccessfully analyzed: {success_count}/{len(prediction_files)} files")
    print(f"\n{'=' * 80}")
    print("Batch analysis complete!")
    print(f"{'=' * 80}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze NL-to-SQL prediction errors and categorize them",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze single prediction file (using defaults from script)
  python error_analysis.py
  
  # Analyze specific prediction file
  python error_analysis.py --predictions path/to/prediction.json
  
  # Analyze all prediction files in a directory
  python error_analysis.py --analyze-all --base-dir ./text-to-sql/evaluation_results
  
  # Custom database and ground truth
  python error_analysis.py --db path/to/db.sqlite --ground-truth path/to/gt.json
        """
    )
    
    parser.add_argument(
        "--db",
        default=DB_PATH,
        help=f"Path to SQLite database (default: {DB_PATH})"
    )
    parser.add_argument(
        "--ground-truth",
        default=GROUND_TRUTH_PATH,
        help=f"Path to ground truth JSON file (default: {GROUND_TRUTH_PATH})"
    )
    parser.add_argument(
        "--predictions",
        default=PREDICTION_PATH,
        help=f"Path to predictions JSON file (default: {PREDICTION_PATH})"
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help=f"Output directory for results (default: {OUTPUT_DIR})"
    )
    parser.add_argument(
        "--analyze-all",
        action="store_true",
        help="Analyze all prediction files in the base directory"
    )
    parser.add_argument(
        "--base-dir",
        default="./text-to-sql/evaluation_results",
        help="Base directory to search for prediction files (used with --analyze-all)"
    )
    parser.add_argument(
        "--save-local",
        action="store_true",
        default=True,
        help="Save error reports in same directory as predictions (default: True)"
    )
    parser.add_argument(
        "--save-central",
        action="store_true",
        help="Save all reports in central output directory instead of locally"
    )
    
    args = parser.parse_args()
    
    save_local = not args.save_central if args.save_central else args.save_local
    
    try:
        if args.analyze_all:
            analyze_all_results(
                args.db,
                args.ground_truth,
                args.base_dir,
                save_local=save_local
            )
        else:
            print("=" * 80)
            print("NL-to-SQL ERROR ANALYSIS TOOL")
            print("=" * 80)
            print(f"Database: {args.db}")
            print(f"Ground Truth: {args.ground_truth}")
            print(f"Predictions: {args.predictions}")
            print(f"Output Directory: {args.output_dir}")
            print("=" * 80)
            
            analyzer = ErrorAnalyzer(args.db, args.ground_truth, args.predictions)
            analyzer.output_dir = args.output_dir
            analyzer.load_data()
            analyzer.analyze()
            analyzer.save_report()
            analyzer.save_detailed_json()
            analyzer.close()
            
            print("\n" + "=" * 80)
            print("Analysis complete!")
            print("=" * 80)
        
        return 0
        
    except FileNotFoundError as e:
        print(f"\n{e}")
        return 1
    except ConnectionError as e:
        print(f"\n{e}")
        return 1
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user.")
        return 1
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    main()