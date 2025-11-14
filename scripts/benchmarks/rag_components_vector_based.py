import sqlite3
import re
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Tuple, Set

embedding_model = SentenceTransformer('all-MiniLM-L6-v2') 

def create_table_descriptions(schema_statements: list) -> List[Tuple[str, str, str]]:
   
    table_info = []
    for stmt in schema_statements:
        match = re.search(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?([^\s(]+)", stmt, re.IGNORECASE)
        if not match:
            continue
        
        table_name = match.group(1)
        
        columns_match = re.search(r"\((.*)\)", stmt, re.DOTALL)
        if columns_match:
            columns_text = columns_match.group(1)
            columns = re.findall(r"(\w+)\s+(\w+)", columns_text)
            column_names = [col[0] for col in columns if col[0].upper() not in ['PRIMARY', 'FOREIGN', 'UNIQUE', 'CHECK', 'KEY', 'CONSTRAINT']]
            
            description = f"Table {table_name} contains columns: {', '.join(column_names)}"
            table_info.append((table_name, stmt, description))
    
    return table_info

def extract_foreign_key_relationships(schema_statements: list) -> dict:

    relationships = {}
    
    for stmt in schema_statements:
        match = re.search(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?([^\s(]+)", stmt, re.IGNORECASE)
        if not match:
            continue
        
        table_name = match.group(1)
        
        fk_matches = re.findall(r"FOREIGN KEY.*?REFERENCES\s+([^\s(]+)", stmt, re.IGNORECASE)
        if fk_matches:
            relationships[table_name] = fk_matches
    
    return relationships

def get_related_tables(selected_tables: Set[str], relationships: dict) -> Set[str]:

    related = set(selected_tables)
    
    for table in selected_tables:
        if table in relationships:
            related.update(relationships[table])
    
    for table, refs in relationships.items():
        if any(ref in selected_tables for ref in refs):
            related.add(table)
    
    return related

def get_pruned_schema_vector(
    schema_sql: str, 
    question: str, 
    top_k: int = 5, 
    threshold: float = 0.3,
    include_related: bool = True
) -> str:
  
    try:
        schema_statements = re.findall(r"CREATE TABLE[\s\S]+?;", schema_sql, re.IGNORECASE)
        
        if not schema_statements:
            print("No CREATE TABLE statements found in schema")
            return ""
        
        table_info = create_table_descriptions(schema_statements)
        
        if not table_info:
            print("Could not extract table information")
            return ""
        
        question_embedding = embedding_model.encode(question, convert_to_numpy=True)
        table_descriptions = [desc for _, _, desc in table_info]
        table_embeddings = embedding_model.encode(table_descriptions, convert_to_numpy=True)
        
        similarities = np.dot(table_embeddings, question_embedding) / (
            np.linalg.norm(table_embeddings, axis=1) * np.linalg.norm(question_embedding)
        )
        
        sorted_indices = np.argsort(similarities)[::-1]
        
        selected_tables = set()
        similarity_info = []
        
        for idx in sorted_indices:
            if similarities[idx] < threshold:
                break
            if len(selected_tables) >= top_k:
                break
            
            table_name, _, _ = table_info[idx]
            selected_tables.add(table_name)
            similarity_info.append(f"{table_name} (similarity: {similarities[idx]:.3f})")
        
        if include_related and selected_tables:
            relationships = extract_foreign_key_relationships(schema_statements)
            all_tables = get_related_tables(selected_tables, relationships)
            
            new_tables = all_tables - selected_tables
            if new_tables:
                similarity_info.append(f"+ {len(new_tables)} related tables: {', '.join(new_tables)}")
            
            selected_tables = all_tables
        
        pruned_statements = []
        table_name_to_stmt = {name: stmt for name, stmt, _ in table_info}
        
        for table_name in selected_tables:
            if table_name in table_name_to_stmt:
                pruned_statements.append(table_name_to_stmt[table_name])
        
        print(f"Pruned schema contains {len(pruned_statements)} tables for question: '{question}'")
        print(f"Selected: {', '.join(similarity_info)}")
        
        return "\n\n".join(pruned_statements)
        
    except Exception as e:
        print(f"Failed to retrieve pruned schema: {e}")
        import traceback
        traceback.print_exc()
        return ""


