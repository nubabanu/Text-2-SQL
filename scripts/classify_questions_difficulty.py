# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import argparse
import json
import os
import re
from collections import Counter
from typing import Any


def count_sql_features(query: str | None) -> dict[str, int] | None:
    if query is None or query == "null":
        return None

    return {
        "joins": len(re.findall(r"\bJOIN\b", query, re.IGNORECASE)),
        "subqueries": max(len(re.findall(r"\bSELECT\b", query, re.IGNORECASE)) - 1, 0),
        "aggregations": len(re.findall(r"\b(COUNT|SUM|AVG|MAX|MIN|DENSE_RANK)\b", query, re.IGNORECASE)),
        "where_clauses": len(re.findall(r"\bWHERE\b", query, re.IGNORECASE)),
        "group_by": len(re.findall(r"\bGROUP BY\b", query, re.IGNORECASE)),
        "order_by": len(re.findall(r"\bORDER BY\b", query, re.IGNORECASE)),
        "having": len(re.findall(r"\bHAVING\b", query, re.IGNORECASE)),
        "datetime_ops": len(re.findall(r"\b(datetime|strftime)\b", query, re.IGNORECASE)),
        "window_functions": len(re.findall(r"\bOVER\b", query, re.IGNORECASE)),
    }


def classify_difficulty(query: str | None) -> str:
    features = count_sql_features(query)
    if features is None:
        return "Unanswerable"

    score = (
        features["joins"] * 2
        + features["subqueries"] * 3
        + features["aggregations"] * 1
        + features["window_functions"] * 3
        + features["datetime_ops"] * 1
        + features["group_by"] * 2
        + features["having"] * 2
    )
    if score <= 5:
        return "Easy"
    if score <= 12:
        return "Medium"
    return "Hard"


def load_and_classify_questions(file_path: str) -> list[dict[str, Any]]:
    with open(file_path, encoding="utf-8") as handle:
        data = json.load(handle)

    return [
        {
            "id": item.get("id"),
            "question": item.get("question"),
            "difficulty": classify_difficulty(item.get("query")),
            "query": item.get("query"),
        }
        for item in data
    ]


def create_pie_chart(
    classifications: list[dict[str, Any]],
    output_path: str = "question_difficulty_distribution.png",
    show: bool = False,
) -> Counter[str]:
    import matplotlib.pyplot as plt

    difficulty_counts: Counter[str] = Counter(item["difficulty"] for item in classifications)
    order = ["Easy", "Medium", "Hard", "Unanswerable"]
    labels = [d for d in order if d in difficulty_counts]
    sizes = [difficulty_counts[d] for d in labels]
    colors = ["#66c2a5", "#fc8d62", "#e78ac3", "#a6d854"]

    plt.figure(figsize=(10, 8))
    plt.pie(
        sizes,
        labels=labels,
        colors=colors[: len(labels)],
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 12, "weight": "bold"},
    )
    plt.title(
        "Distribution of Question Difficulty Levels\nin MIMIC-IV Text-to-SQL Dataset",
        fontsize=16,
        weight="bold",
        pad=20,
    )
    legend_labels = [f"{label}: {count} questions" for label, count in zip(labels, sizes, strict=True)]
    plt.legend(legend_labels, loc="upper left", bbox_to_anchor=(1.1, 1), fontsize=11)
    plt.axis("equal")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Pie chart saved to: {output_path}")
    if show:
        plt.show()
    return difficulty_counts


def print_statistics(classifications: list[dict[str, Any]]) -> None:
    difficulty_counts = Counter(item["difficulty"] for item in classifications)
    total = len(classifications)
    print("\n" + "=" * 60)
    print("QUESTION DIFFICULTY CLASSIFICATION STATISTICS")
    print("=" * 60)
    print(f"\nTotal Questions: {total}\n\nDistribution:\n" + "-" * 60)
    for difficulty in ("Easy", "Medium", "Hard", "Unanswerable"):
        if difficulty in difficulty_counts:
            count = difficulty_counts[difficulty]
            percentage = (count / total) * 100 if total else 0.0
            print(f"{difficulty:15} : {count:4} questions ({percentage:5.1f}%)")
    print("-" * 60)


def save_classifications(
    classifications: list[dict[str, Any]], output_path: str = "classified_questions.json"
) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(classifications, handle, indent=2, ensure_ascii=False)
    print(f"\nClassifications saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify questions by SQL difficulty and create a pie chart"
    )
    parser.add_argument(
        "--input", "-i", default="evaluation_data/annotated.json", help="Path to annotated.json"
    )
    parser.add_argument(
        "--pie-output",
        "-p",
        default="visualization_output/question_difficulty_distribution.png",
        help="Path to save the pie chart image",
    )
    parser.add_argument(
        "--classified-output",
        "-o",
        default="evaluation_data/classified_questions.json",
        help="Path to save the classified questions JSON",
    )
    parser.add_argument("--show", action="store_true", help="Display the pie chart window")
    args = parser.parse_args()

    classifications = load_and_classify_questions(args.input)
    print_statistics(classifications)
    create_pie_chart(classifications, output_path=args.pie_output, show=args.show)
    save_classifications(classifications, output_path=args.classified_output)


if __name__ == "__main__":
    main()
