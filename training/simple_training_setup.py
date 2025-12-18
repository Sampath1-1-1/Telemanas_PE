"""
Simple Text-to-SQL Training Guide
================================

This guide provides multiple approaches to train your model on the provided examples,
including both local training and cloud-based alternatives.
"""

import json
import csv

def prepare_training_data():
    """
    Convert your examples into a structured training dataset
    """
    
    training_examples = [
        {
            "instruction": "Convert the following question to SQL query for a healthcare database.",
            "input": "Give the triage wise distribution which may show how many Emergency call (or percentage) recorded in last month. Context: Triage column contains call categories - Emergency, Routine, Information, etc.",
            "output": """SELECT "source"."triage" AS "triage", COUNT(*) AS "count" FROM Table WHERE ("source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-1 month'))) AND ("source"."created_time" < DATE_TRUNC('month', NOW())) GROUP BY "source"."triage" ORDER BY "source"."triage" ASC"""
        },
        {
            "instruction": "Convert the following question to SQL query for a healthcare database.",
            "input": "Give TMC wise call distribution for UP state. Context: Columns statename & tmcname involved. One State have multiple TMCs",
            "output": """SELECT "source"."user_id__tmcname" AS "user_id__tmcname", COUNT(*) AS "count" FROM Table WHERE "source"."user_id__statename" = 'Uttar_Pradesh' GROUP BY "source"."user_id__tmcname" ORDER BY "source"."user_id__tmcname" ASC"""
        },
        {
            "instruction": "Convert the following question to SQL query for a healthcare database.",
            "input": "What are the average talk time in minutes for each triage category for the last 6 months. Context: Column - customertalktime (HH:MM:SS) and triage",
            "output": """SELECT "source"."triage" AS "triage", CAST(AVG(EXTRACT(EPOCH FROM COALESCE(NULLIF("source".customertalktime, '0'), '00:00:00')::time) / 60) AS NUMERIC) AS average_talk_time_minutes, COUNT("source".call_id) AS "count" FROM Table WHERE ("source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-6 month'))) AND ("source"."created_time" < DATE_TRUNC('month', NOW())) GROUP BY "source"."triage" ORDER BY "source"."triage" ASC"""
        },
        {
            "instruction": "Convert the following question to SQL query for a healthcare database.",
            "input": "District wise incoming & outgoing calls of Karnataka state. Context: columns - district_name & statename",
            "output": """SELECT "source"."call_types" AS "call_types", "source"."district_name" AS "district_name", count(distinct "source"."call_id") AS "count" FROM Table WHERE "source"."config_state - state_name" = 'KARNATAKA' GROUP BY "source"."call_types", "source"."district_name" ORDER BY "source"."call_types" ASC, "source"."district_name" ASC"""
        },
        {
            "instruction": "Convert the following question to SQL query for a healthcare database.",
            "input": "Age wise distribution of calls. Context: Column - Age & TeleMANAS id",
            "output": """SELECT CASE WHEN "patient - telemanas_id__age" BETWEEN 0 AND 12 THEN '0-12' WHEN "patient - telemanas_id__age" BETWEEN 13 AND 17 THEN '13-17' WHEN "patient - telemanas_id__age" BETWEEN 18 AND 45 THEN '18-45' WHEN "patient - telemanas_id__age" BETWEEN 46 AND 64 THEN '46-64' ELSE '65+' END AS Age_Bins, ROUND(COUNT(DISTINCT telemanas_id) * 100.0 / SUM(COUNT(DISTINCT telemanas_id)) OVER (), 1) AS Percentage FROM Table WHERE "patient - telemanas_id__age" IS NOT NULL GROUP BY Age_Bins"""
        },
        {
            "instruction": "Convert the following question to SQL query for a healthcare database.",
            "input": "Call trends throughout the duration. Context: Column - CreatedTime",
            "output": """SELECT CAST("source"."created_time" AS date) AS "created_time", COUNT(*) AS "count" FROM Table GROUP BY CAST("source"."created_time" AS date) ORDER BY CAST("source"."created_time" AS date) ASC"""
        },
        {
            "instruction": "Convert the following question to SQL query for a healthcare database.",
            "input": "Busiest hour of the day. Context: Column - CreatedTime, Callid",
            "output": """SELECT CAST(extract(hour from CAST("source"."created_time" AS timestamp)) AS integer) AS "created_time", count(distinct "source"."call_id") AS "count" FROM Table GROUP BY CAST(extract(hour from CAST("source"."created_time" AS timestamp)) AS integer) ORDER BY CAST(extract(hour from CAST("source"."created_time" AS timestamp)) AS integer) ASC"""
        },
        {
            "instruction": "Convert the following question to SQL query for a healthcare database.",
            "input": "Gender distribution of calls in the last 6 months",
            "output": """SELECT "source"."gender" AS "gender", COUNT(*) AS "count" FROM Table WHERE ("source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-6 month'))) AND ("source"."created_time" < DATE_TRUNC('month', NOW())) GROUP BY "source"."gender" ORDER BY "source"."gender" ASC"""
        },
        {
            "instruction": "Convert the following question to SQL query for a healthcare database.",
            "input": "User role wise customer talk time with distribution across state. Context: Columns - Statename, User_role, Customer talk time",
            "output": """SELECT "source"."user_id__user_role" AS "user_id__user_role", "source"."config_state - state_name" AS "config_state - state_name", CAST(AVG(EXTRACT(EPOCH FROM COALESCE(NULLIF(customertalktime, '0'), '00:00:00')::time) / 60) AS NUMERIC) AS average_talk_time_minutes FROM Table WHERE ("source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-1 month'))) AND ("source"."created_time" < DATE_TRUNC('month', NOW())) GROUP BY "source"."user_id__user_role", "source"."config_state - state_name" ORDER BY "source"."user_id__user_role" ASC, "source"."config_state - state_name" ASC"""
        }
    ]
    
    return training_examples

def save_for_different_platforms():
    """
    Save training data in formats suitable for different training platforms
    """
    data = prepare_training_data()
    
    # 1. For Hugging Face fine-tuning
    print("1. Saving for Hugging Face format...")
    with open('huggingface_training_data.json', 'w') as f:
        json.dump(data, f, indent=2)
    
    # 2. For OpenAI fine-tuning (JSONL format)
    print("2. Saving for OpenAI fine-tuning format...")
    with open('openai_training_data.jsonl', 'w') as f:
        for item in data:
            openai_format = {
                "prompt": f"{item['instruction']}\n\nQuestion: {item['input']}\n\nSQL:",
                "completion": f" {item['output']}"
            }
            f.write(json.dumps(openai_format) + '\n')
    
    # 3. For CSV-based training
    print("3. Saving CSV format...")
    with open('csv_training_data.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['instruction', 'input', 'output'])
        writer.writeheader()
        writer.writerows(data)
    
    # 4. For LLaMA/Alpaca style training
    print("4. Saving for LLaMA/Alpaca format...")
    alpaca_format = []
    for item in data:
        alpaca_format.append({
            "instruction": item['instruction'],
            "input": item['input'],
            "output": item['output']
        })
    
    with open('alpaca_training_data.json', 'w') as f:
        json.dump(alpaca_format, f, indent=2)
    
    print("\nFiles created:")
    print("- huggingface_training_data.json (for Transformers library)")
    print("- openai_training_data.jsonl (for OpenAI fine-tuning)")
    print("- csv_training_data.csv (for general use)")
    print("- alpaca_training_data.json (for LLaMA/Alpaca style models)")

def create_training_guide():
    """
    Create a comprehensive training guide
    """
    guide = """
# Text-to-SQL Model Training Guide

## Option 1: Local Training with Transformers

### Prerequisites:
```bash
pip install transformers torch datasets pandas
```

### Basic Training Script:
```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Trainer, TrainingArguments
import json

# Load your data
with open('huggingface_training_data.json', 'r') as f:
    data = json.load(f)

# Initialize model
model_name = "t5-small"  # Start with small model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Training configuration
training_args = TrainingArguments(
    output_dir="./sql-model",
    num_train_epochs=5,
    per_device_train_batch_size=2,
    save_steps=100,
    logging_steps=10,
)

# Train (implement dataset class and trainer)
```

## Option 2: OpenAI Fine-tuning (Easiest)

### Prerequisites:
```bash
pip install openai
```

### Steps:
1. Upload training data:
```bash
openai api fine_tunes.create -t openai_training_data.jsonl -m text-davinci-003
```

2. Monitor training:
```bash
openai api fine_tunes.follow -i <fine_tune_id>
```

3. Use fine-tuned model:
```python
import openai
response = openai.Completion.create(
    model="your-fine-tuned-model",
    prompt="Convert to SQL: Show gender distribution",
    max_tokens=200
)
```

## Option 3: Google Colab Training (Free GPU)

1. Upload your data to Google Drive
2. Use this Colab notebook template:

```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Install dependencies
!pip install transformers datasets

# Load and train your model
# (Use the local training script above)
```

## Option 4: Hugging Face AutoTrain (No Code)

1. Go to https://huggingface.co/autotrain
2. Upload your CSV file
3. Select "Text to Text Generation" task
4. Configure training parameters
5. Start training

## Option 5: Using Your Current System

### Integrate with existing LLM handler:
1. Fine-tune your CodeS-1B model on the examples
2. Replace the current model with your fine-tuned version
3. Update the prompt to match your training format

### Modified LLM Handler:
```python
class CustomSQLHandler(LLMHandler):
    def __init__(self):
        # Load your fine-tuned model instead
        self.model_name = "path/to/your/fine-tuned-model"
        super().__init__(self.model_name)
    
    def query_sql(self, user_query, schema_hint):
        # Use your trained format
        prompt = f"Convert the following question to SQL query for a healthcare database.\\n\\nQuestion: {user_query}\\n\\nSQL:"
        return self.generate_sql(prompt)
```

## Recommendation:

For your use case, I recommend:

1. **Start with OpenAI fine-tuning** (if budget allows) - easiest and fastest
2. **Use Google Colab** for free GPU training with T5-small/base
3. **Gradually expand** your dataset with more examples
4. **Test thoroughly** with your specific database schema

## Data Augmentation Tips:

1. Create variations of questions:
   - "Show gender distribution" → "Display gender breakdown"
   - "Triage wise calls" → "Calls by triage category"

2. Add state/district variations:
   - "Karnataka" → "Kerala", "Tamil Nadu", etc.
   - "UP" → "Uttar Pradesh", "Maharashtra", etc.

3. Time period variations:
   - "last month" → "previous month", "past 30 days"
   - "6 months" → "half year", "180 days"

## Testing Strategy:

1. Hold out 20% of your data for testing
2. Test with variations of your original questions
3. Test with completely new question patterns
4. Validate SQL syntax and execution
5. Check results accuracy

"""
    
    with open('training_guide.md', 'w') as f:
        f.write(guide)
    
    print("Comprehensive training guide saved to 'training_guide.md'")

if __name__ == "__main__":
    print("TEXT-TO-SQL TRAINING DATA PREPARATION")
    print("=" * 50)
    
    # Save data in different formats
    save_for_different_platforms()
    
    # Create comprehensive guide
    create_training_guide()
    
    print("\n" + "="*50)
    print("NEXT STEPS:")
    print("1. Choose a training platform (see training_guide.md)")
    print("2. Install required dependencies")
    print("3. Start with a small model (T5-small or GPT-3.5)")
    print("4. Gradually increase dataset size")
    print("5. Test and iterate")
    print("="*50)