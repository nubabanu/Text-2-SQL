import json
import matplotlib.pyplot as plt
import re
from collections import Counter
import argparse
import os

def count_sql_features(query):
    if query is None or query == "null":
        return None
    
    features = {
        'joins': len(re.findall(r'\bJOIN\b', query, re.IGNORECASE)),
        'subqueries': len(re.findall(r'\bSELECT\b', query, re.IGNORECASE)) - 1,  
        'aggregations': len(re.findall(r'\b(COUNT|SUM|AVG|MAX|MIN|DENSE_RANK)\b', query, re.IGNORECASE)),
        'where_clauses': len(re.findall(r'\bWHERE\b', query, re.IGNORECASE)),
        'group_by': len(re.findall(r'\bGROUP BY\b', query, re.IGNORECASE)),
        'order_by': len(re.findall(r'\bORDER BY\b', query, re.IGNORECASE)),
        'having': len(re.findall(r'\bHAVING\b', query, re.IGNORECASE)),
        'datetime_ops': len(re.findall(r'\b(datetime|strftime)\b', query, re.IGNORECASE)),
        'window_functions': len(re.findall(r'\bOVER\b', query, re.IGNORECASE)),
    }
    return features

def classify_difficulty(query):
    
    if query is None or query == "null":
        return "Unanswerable"
    
    features = count_sql_features(query)
    
    score = 0

    score += features['joins'] * 2
  
    score += features['subqueries'] * 3

    score += features['aggregations'] * 1

    score += features['window_functions'] * 3

    score += features['datetime_ops'] * 1

    score += features['group_by'] * 2
    score += features['having'] * 2

    if score <= 5:
        return "Easy"
    elif score <= 12:
        return "Medium"
    else:
        return "Hard"

def load_and_classify_questions(file_path):

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    classifications = []
    for item in data:
        difficulty = classify_difficulty(item.get('query'))
        classifications.append({
            'id': item.get('id'),
            'question': item.get('question'),
            'difficulty': difficulty,
            'query': item.get('query')
        })
    
    return classifications

def create_pie_chart(classifications, output_path='question_difficulty_distribution.png', show=False):
    difficulty_counts = Counter([item['difficulty'] for item in classifications])
    
    order = ['Easy', 'Medium', 'Hard', 'Unanswerable']
    labels = []
    sizes = []
    colors = ['#66c2a5', '#fc8d62', '#e78ac3', '#a6d854']
    
    for difficulty in order:
        if difficulty in difficulty_counts:
            labels.append(difficulty)
            sizes.append(difficulty_counts[difficulty])
    
    plt.figure(figsize=(10, 8))
    plt.pie(sizes, labels=labels, colors=colors[:len(labels)], autopct='%1.1f%%', 
            startangle=90, textprops={'fontsize': 12, 'weight': 'bold'})
    plt.title('Distribution of Question Difficulty Levels\nin MIMIC-IV Text-to-SQL Dataset', 
              fontsize=16, weight='bold', pad=20)
    
    legend_labels = [f'{label}: {count} questions' for label, count in zip(labels, sizes)]
    plt.legend(legend_labels, loc='upper left', bbox_to_anchor=(1.1, 1), fontsize=11)
    
    plt.axis('equal')
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Pie chart saved to: {output_path}")
    if show:
        plt.show()
    
    return difficulty_counts

def print_statistics(classifications):
    difficulty_counts = Counter([item['difficulty'] for item in classifications])
    total = len(classifications)
    
    print("\n" + "="*60)
    print("QUESTION DIFFICULTY CLASSIFICATION STATISTICS")
    print("="*60)
    print(f"\nTotal Questions: {total}")
    print("\nDistribution:")
    print("-" * 60)
    
    for difficulty in ['Easy', 'Medium', 'Hard', 'Unanswerable']:
        if difficulty in difficulty_counts:
            count = difficulty_counts[difficulty]
            percentage = (count / total) * 100
            print(f"{difficulty:15} : {count:4} questions ({percentage:5.1f}%)")
    
    print("-" * 60)
    
    print("\n" + "="*60)
    print("SAMPLE QUESTIONS BY DIFFICULTY")
    print("="*60)
    
    for difficulty in ['Easy', 'Medium', 'Hard', 'Unanswerable']:
        examples = [item for item in classifications if item['difficulty'] == difficulty][:2]
        if examples:
            print(f"\n{difficulty.upper()} Examples:")
            print("-" * 60)
            for i, ex in enumerate(examples, 1):
                print(f"\n{i}. {ex['question'][:100]}...")
                if ex['query'] and ex['query'] != 'null':
                    print(f"   Query complexity indicators: {count_sql_features(ex['query'])}")

def save_classifications(classifications, output_path='classified_questions.json'):
    dir_name = os.path.dirname(output_path) or '.'
    os.makedirs(dir_name, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(classifications, f, indent=2, ensure_ascii=False)
    print(f"\nClassifications saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Classify questions by SQL difficulty and create a pie chart")
    parser.add_argument('--input', '-i', default=r"c:\\Uni\\Bachelorarbeit\\bachelor_thesis_project\\evaluation_data\\annotated.json",
                        help='Path to annotated.json input file')
    parser.add_argument('--pie-output', '-p', default='visualization_output/question_difficulty_distribution.png',
                        help='Path to save the pie chart image')
    parser.add_argument('--classified-output', '-o', default='evaluation_data/classified_questions.json',
                        help='Path to save the classified questions JSON')
    parser.add_argument('--show', action='store_true', help='Display the pie chart window')

    args = parser.parse_args()
    file_path = args.input
    
    print("Loading and classifying questions...")
    classifications = load_and_classify_questions(file_path)
    
    # Print statistics
    print_statistics(classifications)
    
    # Create pie chart
    print("\nGenerating pie chart...")
    difficulty_counts = create_pie_chart(classifications, 
                                        output_path=args.pie_output,
                                        show=args.show)
    
    # Save classifications
    save_classifications(classifications, 
                        output_path=args.classified_output)
    
    print("\n" + "="*60)
    print("Classification complete!")
    print("="*60)

if __name__ == "__main__":
    main()
