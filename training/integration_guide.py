"""
Integration Guide: Using Your Training Data with Current System
==============================================================

This guide shows how to integrate your training examples with the existing
LLM handler to improve SQL generation.
"""

def create_enhanced_prompt_system():
    """
    Show how to enhance your current system with training examples
    """
    
    training_examples = """
# Enhanced Prompt with Your Training Examples

Add these examples to your LLM handler prompt for immediate improvement:

## Example Training Data Integration:

```python
# In llm_handler.py, enhance the prompt with your examples:

def query_sql(self, user_query: str, schema_hint: str) -> str:
    # Your existing code...
    
    # Enhanced prompt with your training examples
    prompt = f'''You are an expert SQL assistant for healthcare data analysis.
    
TRAINING EXAMPLES:

Example 1:
Question: Give the triage wise distribution which may show how many Emergency call recorded in last month
Context: Triage column contains call categories - Emergency, Routine, Information, etc.
SQL: SELECT "source"."triage" AS "triage", COUNT(*) AS "count" FROM Table WHERE ("source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-1 month'))) AND ("source"."created_time" < DATE_TRUNC('month', NOW())) GROUP BY "source"."triage" ORDER BY "source"."triage" ASC;

Example 2:
Question: Give TMC wise call distribution for UP state
Context: Columns statename & tmcname involved. One State have multiple TMCs
SQL: SELECT "source"."user_id__tmcname" AS "user_id__tmcname", COUNT(*) AS "count" FROM Table WHERE "source"."user_id__statename" = 'Uttar_Pradesh' GROUP BY "source"."user_id__tmcname" ORDER BY "source"."user_id__tmcname" ASC;

Example 3:
Question: Age wise distribution of calls
Context: Column - Age & TeleMANAS id
SQL: SELECT CASE WHEN "patient - telemanas_id__age" BETWEEN 0 AND 12 THEN '0-12' WHEN "patient - telemanas_id__age" BETWEEN 13 AND 17 THEN '13-17' WHEN "patient - telemanas_id__age" BETWEEN 18 AND 45 THEN '18-45' WHEN "patient - telemanas_id__age" BETWEEN 46 AND 64 THEN '46-64' ELSE '65+' END AS Age_Bins, ROUND(COUNT(DISTINCT telemanas_id) * 100.0 / SUM(COUNT(DISTINCT telemanas_id)) OVER (), 1) AS Percentage FROM Table WHERE "patient - telemanas_id__age" IS NOT NULL GROUP BY Age_Bins;

Example 4:
Question: Gender distribution of calls in the last 6 months
SQL: SELECT "source"."gender" AS "gender", COUNT(*) AS "count" FROM Table WHERE ("source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-6 month'))) AND ("source"."created_time" < DATE_TRUNC('month', NOW())) GROUP BY "source"."gender" ORDER BY "source"."gender" ASC;

IMPORTANT PATTERNS FROM EXAMPLES:
- Use DATE_TRUNC for time-based filtering
- Always use double quotes around column names
- Use CASE statements for age binning
- Use COUNT(*) or COUNT(DISTINCT column) appropriately
- Always include ORDER BY for consistent results
- Use proper interval syntax: INTERVAL '-6 month'

{schema_hint}
Below is the processed data from user query: {extracted_info}
Question: {enhanced_query}
SQL:'''
    
    # Rest of your existing code...
```
"""
    
    return training_examples

def create_few_shot_examples():
    """
    Create few-shot examples for immediate use
    """
    
    few_shot_examples = {
        "triage_distribution": {
            "question": "triage wise distribution",
            "sql_pattern": 'SELECT "source"."triage", COUNT(*) as count FROM Table GROUP BY "source"."triage" ORDER BY "source"."triage"'
        },
        "state_distribution": {
            "question": "state wise distribution", 
            "sql_pattern": 'SELECT "source"."statename", COUNT(*) as count FROM Table GROUP BY "source"."statename" ORDER BY "source"."statename"'
        },
        "time_filtering": {
            "question": "last month|6 months|previous",
            "sql_pattern": 'WHERE ("source"."created_time" >= DATE_TRUNC(\'month\', (NOW() + INTERVAL \'-N month\'))) AND ("source"."created_time" < DATE_TRUNC(\'month\', NOW()))'
        },
        "age_binning": {
            "question": "age wise|age distribution",
            "sql_pattern": 'CASE WHEN "patient - telemanas_id__age" BETWEEN 0 AND 12 THEN \'0-12\' WHEN "patient - telemanas_id__age" BETWEEN 13 AND 17 THEN \'13-17\' ELSE \'18+\' END AS Age_Bins'
        }
    }
    
    return few_shot_examples

def create_pattern_matching_system():
    """
    Create a pattern matching system for common queries
    """
    
    pattern_system = """
# Pattern-Based SQL Generation System

Add this to your LLM handler for immediate improvement:

```python
import re

class EnhancedLLMHandler(LLMHandler):
    def __init__(self, model_name="seeklhy/codes-1b", url=None):
        super().__init__(model_name, url)
        self.patterns = {
            'triage_distribution': {
                'keywords': ['triage', 'distribution', 'emergency', 'routine'],
                'template': '''SELECT "source"."triage" AS "triage", COUNT(*) AS "count" FROM Table {time_filter} GROUP BY "source"."triage" ORDER BY "source"."triage" ASC'''
            },
            'gender_distribution': {
                'keywords': ['gender', 'male', 'female', 'distribution'],
                'template': '''SELECT "source"."gender" AS "gender", COUNT(*) AS "count" FROM Table {time_filter} GROUP BY "source"."gender" ORDER BY "source"."gender" ASC'''
            },
            'age_distribution': {
                'keywords': ['age', 'distribution', 'age wise'],
                'template': '''SELECT CASE WHEN "patient - telemanas_id__age" BETWEEN 0 AND 12 THEN '0-12' WHEN "patient - telemanas_id__age" BETWEEN 13 AND 17 THEN '13-17' WHEN "patient - telemanas_id__age" BETWEEN 18 AND 45 THEN '18-45' WHEN "patient - telemanas_id__age" BETWEEN 46 AND 64 THEN '46-64' ELSE '65+' END AS Age_Bins, COUNT(*) AS count FROM Table WHERE "patient - telemanas_id__age" IS NOT NULL GROUP BY Age_Bins'''
            },
            'state_wise': {
                'keywords': ['state', 'distribution', 'state wise'],
                'template': '''SELECT "source"."statename" AS "statename", COUNT(*) AS "count" FROM Table {state_filter} GROUP BY "source"."statename" ORDER BY "source"."statename" ASC'''
            }
        }
    
    def detect_query_pattern(self, query):
        query_lower = query.lower()
        for pattern_name, pattern_info in self.patterns.items():
            if any(keyword in query_lower for keyword in pattern_info['keywords']):
                return pattern_name, pattern_info['template']
        return None, None
    
    def extract_time_filter(self, query):
        time_filters = {
            'last month': '''WHERE ("source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-1 month'))) AND ("source"."created_time" < DATE_TRUNC('month', NOW()))''',
            '6 months': '''WHERE ("source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-6 month'))) AND ("source"."created_time" < DATE_TRUNC('month', NOW()))''',
            'current month': '''WHERE ("source"."created_time" >= DATE_TRUNC('month', NOW()))'''
        }
        
        query_lower = query.lower()
        for time_phrase, filter_sql in time_filters.items():
            if time_phrase in query_lower:
                return filter_sql
        return ""
    
    def extract_state_filter(self, query, extracted_state=None):
        if extracted_state:
            return f'''WHERE "source"."statename" = '{extracted_state}' '''
        return ""
    
    def query_sql(self, user_query: str, schema_hint: str) -> str:
        # Check for pattern matches first
        pattern_name, template = self.detect_query_pattern(user_query)
        
        if pattern_name:
            print(f"Using pattern: {pattern_name}")
            
            # Extract filters
            time_filter = self.extract_time_filter(user_query)
            state_name = self._extract_state_directly(user_query)
            state_filter = self.extract_state_filter(user_query, state_name)
            
            # Apply template
            sql = template.format(
                time_filter=time_filter,
                state_filter=state_filter
            )
            
            # Clean up extra spaces and formatting
            sql = re.sub(r'\s+', ' ', sql).strip()
            return sql
        
        # Fall back to original LLM generation
        return super().query_sql(user_query, schema_hint)
```

# Usage:
# Replace your LLMHandler with EnhancedLLMHandler in run.py:
# llm = EnhancedLLMHandler()
"""
    
    return pattern_system

def create_immediate_improvements():
    """
    Create immediate improvements you can make today
    """
    
    improvements = """
# Immediate Improvements You Can Make Today

## 1. Enhanced Prompt (5 minutes)
Add your training examples directly to the prompt in llm_handler.py.
This will immediately improve accuracy for similar queries.

## 2. Pattern Matching (30 minutes)  
Implement the pattern matching system above for common query types.
This provides instant, reliable SQL for your most frequent patterns.

## 3. Better State Handling (10 minutes)
Improve state name mapping in convert_queries_to_indian_information.py:

```python
# Add more state variations
state_mappings = {
    "UP": "UTTAR_PRADESH",
    "Uttar Pradesh": "UTTAR_PRADESH", 
    "UTTAR PRADESH": "UTTAR_PRADESH",
    "KA": "KARNATAKA",
    "Karnataka": "KARNATAKA",
    # Add all your training examples states
}
```

## 4. Time Expression Handling (15 minutes)
Add better time parsing:

```python
def parse_time_expressions(query):
    time_patterns = {
        r'last (\d+) months?': lambda m: f"INTERVAL '-{m.group(1)} month'",
        r'previous month': lambda m: "INTERVAL '-1 month'",
        r'past (\d+) days?': lambda m: f"INTERVAL '-{m.group(1)} day'",
        r'this year': lambda m: "INTERVAL '0 year'",
        r'last year': lambda m: "INTERVAL '-1 year'"
    }
    
    for pattern, replacement in time_patterns.items():
        match = re.search(pattern, query.lower())
        if match:
            return replacement(match)
    return None
```

## 5. Column Name Mapping (10 minutes)
Create a mapping for your specific column names:

```python
column_mappings = {
    "triage": '"source"."triage"',
    "gender": '"source"."gender"',
    "age": '"patient - telemanas_id__age"',
    "call_id": '"source"."call_id"',
    "created_time": '"source"."created_time"',
    "state": '"source"."statename"',
    "tmc": '"source"."user_id__tmcname"'
}
```

## 6. Query Validation (20 minutes)
Add basic SQL validation:

```python
def validate_sql(sql):
    # Check for common issues
    issues = []
    
    if 'patient - telemanas_id__age' in sql and '`' not in sql:
        issues.append("Missing backticks around hyphenated column")
    
    if 'GROUP BY' in sql.upper() and 'ORDER BY' not in sql.upper():
        issues.append("Missing ORDER BY clause")
    
    return issues
```

These improvements will immediately enhance your system's accuracy for the types of queries in your training data.
"""
    
    return improvements

if __name__ == "__main__":
    print("INTEGRATION GUIDE: Using Training Data with Current System")
    print("=" * 60)
    
    # Save all guides
    with open('enhanced_prompt_examples.md', 'w') as f:
        f.write(create_enhanced_prompt_system())
    
    with open('pattern_matching_system.py', 'w') as f:
        f.write(create_pattern_matching_system())
    
    with open('immediate_improvements.md', 'w') as f:
        f.write(create_immediate_improvements())
    
    print("Created integration files:")
    print("1. enhanced_prompt_examples.md - Add examples to your prompt")
    print("2. pattern_matching_system.py - Pattern-based SQL generation")  
    print("3. immediate_improvements.md - Quick wins you can implement today")
    print()
    print("RECOMMENDATION:")
    print("Start with #1 (enhanced prompt) - just copy the examples into your")
    print("existing prompt in llm_handler.py for immediate improvement!")