"""
Few-Shot Example Selector for SQL Generation
Selects relevant training examples based on query similarity
"""

import json
import os
from typing import List, Dict
import re


class FewShotSelector:
    def __init__(self, dataset_path: str = None):
        """Initialize with training dataset"""
        if dataset_path is None:
            # Default path to training dataset
            base_dir = os.path.dirname(os.path.dirname(__file__))
            dataset_path = os.path.join(base_dir, "training", "lora_sql_sqlite_v7_train_unique.json")
        
        self.dataset_path = dataset_path
        self.examples = self._load_examples()
        self.categories = self._categorize_examples()
        print(f"✅ Loaded {len(self.examples)} few-shot examples")
        print(f"📊 Categories: {list(self.categories.keys())}")
    
    def _load_examples(self) -> List[Dict]:
        """Load training examples from JSON"""
        try:
            with open(self.dataset_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Convert to standard format
            examples = []
            for item in data:
                # Extract question from instruction
                question = item['instruction'].replace(
                    'Convert the following question into a valid SQLite SQL query:', ''
                ).strip()
                
                examples.append({
                    'question': question,
                    'sql': item['output'],
                    'index': item.get('index', 0)
                })
            
            return examples
        except Exception as e:
            print(f"❌ Error loading examples: {e}")
            return []
    
    def _categorize_examples(self) -> Dict[str, List[Dict]]:
        """Categorize examples by query type"""
        categories = {
            'count': [],
            'aggregation': [],
            'filter': [],
            'time_based': [],
            'group_by': [],
            'join': [],
            'state_filter': [],
            'order_limit': []
        }
        
        for example in self.examples:
            sql = example['sql'].upper()
            question = example['question'].lower()
            
            # Categorize based on SQL patterns
            if 'COUNT(' in sql:
                categories['count'].append(example)
            
            if any(agg in sql for agg in ['SUM(', 'AVG(', 'MAX(', 'MIN(']):
                categories['aggregation'].append(example)
            
            if 'GROUP BY' in sql:
                categories['group_by'].append(example)
            
            if 'ORDER BY' in sql or 'LIMIT' in sql:
                categories['order_limit'].append(example)
            
            if any(time_word in question for time_word in ['month', 'year', 'week', 'day', 'date', 'time']):
                categories['time_based'].append(example)
            
            if 'config_state' in sql or any(state in sql for state in ['KARNATAKA', 'UTTAR', 'MADHYA']):
                categories['state_filter'].append(example)
            
            if 'WHERE' in sql and 'GROUP BY' not in sql:
                categories['filter'].append(example)
        
        return categories
    
    def _calculate_similarity(self, query: str, example: str) -> float:
        """Simple keyword-based similarity score"""
        query_lower = query.lower()
        example_lower = example.lower()
        
        # Extract keywords
        keywords = ['count', 'show', 'list', 'filter', 'group', 'sum', 'average', 
                   'emergency', 'triage', 'state', 'district', 'age', 'gender',
                   'call', 'patient', 'counsellor', 'supervisor']
        
        score = 0.0
        
        # Check keyword overlap
        for keyword in keywords:
            if keyword in query_lower and keyword in example_lower:
                score += 1.0
        
        # Check for state names
        states = ['karnataka', 'uttar pradesh', 'madhya pradesh', 'rajasthan', 
                 'west bengal', 'odisha', 'chhattisgarh']
        for state in states:
            if state in query_lower and state in example_lower:
                score += 2.0  # Higher weight for state matches
        
        # Check for specific fields
        fields = ['age', 'gender', 'triage', 'district', 'call_duration', 
                 'callstatus', 'preferred_language']
        for field in fields:
            if field in query_lower and field in example_lower:
                score += 1.5
        
        return score
    
    def select_examples(self, user_query: str, n_examples: int = 5) -> List[Dict]:
        """Select most relevant examples for the user query"""
        
        # Detect query category
        query_lower = user_query.lower()
        
        # Start with empty pool
        candidate_pool = []
        
        # Add examples from relevant categories
        if 'count' in query_lower or 'how many' in query_lower:
            candidate_pool.extend(self.categories['count'][:10])
        
        if any(word in query_lower for word in ['month', 'year', 'week', 'date']):
            candidate_pool.extend(self.categories['time_based'][:5])
        
        if any(word in query_lower for word in ['group', 'distribution', 'by district', 'by state']):
            candidate_pool.extend(self.categories['group_by'][:5])
        
        if any(word in query_lower for word in ['top', 'bottom', 'highest', 'lowest', 'limit']):
            candidate_pool.extend(self.categories['order_limit'][:5])
        
        # Add state-specific examples if state mentioned
        states = ['karnataka', 'uttar pradesh', 'madhya pradesh', 'rajasthan', 
                 'west bengal', 'odisha', 'chhattisgarh']
        if any(state in query_lower for state in states):
            candidate_pool.extend(self.categories['state_filter'][:8])
        
        # If pool is small, add general examples
        if len(candidate_pool) < 15:
            candidate_pool.extend(self.examples[:20])
        
        # Remove duplicates
        seen = set()
        unique_pool = []
        for ex in candidate_pool:
            key = ex['sql']
            if key not in seen:
                seen.add(key)
                unique_pool.append(ex)
        
        # Calculate similarity scores
        scored_examples = []
        for example in unique_pool:
            score = self._calculate_similarity(user_query, example['question'])
            scored_examples.append((score, example))
        
        # Sort by score and take top N
        scored_examples.sort(key=lambda x: x[0], reverse=True)
        top_examples = [ex for score, ex in scored_examples[:n_examples]]
        
        return top_examples
    
    def format_few_shot_prompt(self, user_query: str, schema_hint: str, n_examples: int = 5) -> str:
        """Generate complete prompt with few-shot examples"""
        
        # Select relevant examples
        examples = self.select_examples(user_query, n_examples)
        
        # Build prompt
        prompt = f"""You are an expert SQL query generator for healthcare call data analysis.

Database Schema:
{schema_hint}

Here are some example queries to learn from:

"""
        
        # Add few-shot examples
        for i, example in enumerate(examples, 1):
            prompt += f"""Example {i}:
Question: {example['question']}
SQL: {example['sql']}

"""
        
        # Add the actual user query
        prompt += f"""Now generate a SQL query for this question:
Question: {user_query}
SQL:"""
        
        return prompt
    
    def get_category_examples(self, category: str, n: int = 3) -> List[Dict]:
        """Get N examples from a specific category"""
        return self.categories.get(category, [])[:n]


# Quick test
if __name__ == "__main__":
    selector = FewShotSelector()
    
    # Test query
    test_query = "Count emergency calls in Karnataka last month"
    examples = selector.select_examples(test_query, n_examples=5)
    
    print(f"\n🔍 Query: {test_query}")
    print(f"\n📋 Selected {len(examples)} examples:")
    for i, ex in enumerate(examples, 1):
        print(f"\n{i}. {ex['question']}")
        print(f"   SQL: {ex['sql']}")
    
    # Test full prompt
    schema = "table1 (telemanasid, config_state - state_name, triage, created_time)"
    full_prompt = selector.format_few_shot_prompt(test_query, schema, n_examples=3)
    print(f"\n\n📝 Full Prompt Preview (first 500 chars):")
    print(full_prompt[:500])
