"""
Training Data Preparation and Model Training Guide
=================================================

This script shows how to prepare your training data and train a text-to-SQL model
using the examples you provided.
"""

import json
import pandas as pd
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Trainer, 
    TrainingArguments,
    DataCollatorForSeq2Seq
)
import torch
from torch.utils.data import Dataset
import re

class TextToSQLDataset(Dataset):
    """Custom dataset for text-to-SQL training"""
    
    def __init__(self, questions, queries, tokenizer, max_length=512):
        self.questions = questions
        self.queries = queries
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.questions)
    
    def __getitem__(self, idx):
        question = self.questions[idx]
        query = self.queries[idx]
        
        # Tokenize input (question)
        inputs = self.tokenizer(
            question,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Tokenize target (SQL query)
        targets = self.tokenizer(
            query,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': targets['input_ids'].squeeze()
        }

def prepare_training_data():
    """
    Prepare your training data from the examples you provided
    """
    
    # Your training examples
    training_data = [
        {
            "question": "Give the triage wise distribution which may show how many Emergency call (or percentage) recorded in last month",
            "context": "Triage column contains call categories - Emergency, Routine, Information, etc.",
            "query": """SELECT
  "source"."triage" AS "triage",
  COUNT(*) AS "count"
FROM
 Table WHERE
  (
    "source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-1 month'))
  )
  AND (
    "source"."created_time" < DATE_TRUNC('month', NOW())
  )
GROUP BY
  "source"."triage"
ORDER BY
  "source"."triage" ASC"""
        },
        {
            "question": "Give TMC wise call distribution for UP state",
            "context": "Columns statename & tmcname involved. One State have multiple TMCs",
            "query": """SELECT
  "source"."user_id__tmcname" AS "user_id__tmcname",
  COUNT(*) AS "count"
FROM
  Table
WHERE
  "source"."user_id__statename" = 'Uttar_Pradesh'
GROUP BY
  "source"."user_id__tmcname"
ORDER BY
  "source"."user_id__tmcname" ASC"""
        },
        {
            "question": "What are the average talk time in minutes for each triage category for the last 6 months",
            "context": "Column - customertalktime (HH:MM:SS) and triage",
            "query": """SELECT
  "source"."triage" AS "triage",
   CAST(AVG(EXTRACT(EPOCH FROM COALESCE(NULLIF("source".customertalktime, '0'), '00:00:00')::time) / 60) AS NUMERIC) AS average_talk_time_minutes,
  COUNT("source".call_id) AS "count"
FROM
  Table WHERE
  (
    "source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-6 month'))
  )
  AND (
    "source"."created_time" < DATE_TRUNC('month', NOW())
  )
GROUP BY
  "source"."triage"
ORDER BY
  "source"."triage" ASC"""
        },
        {
            "question": "District wise incoming & outgoing calls of Karnataka state",
            "context": "columns - district_name & statename",
            "query": """SELECT
  "source"."call_types" AS "call_types",
  "source"."district_name" AS "district_name",
  count(distinct "source"."call_id") AS "count"
FROM
 Table
WHERE
  "source"."config_state - state_name" = 'KARNATAKA'
GROUP BY
  "source"."call_types",
  "source"."district_name"
ORDER BY
  "source"."call_types" ASC,
  "source"."district_name" ASC"""
        },
        {
            "question": "Age wise distribution of calls",
            "context": "Column - Age & TeleMANAS id",
            "query": """SELECT 
 CASE 
      WHEN "patient - telemanas_id__age" BETWEEN 0 AND 12 THEN '0-12'
      WHEN "patient - telemanas_id__age" BETWEEN 13 AND 17 THEN '13-17'
      WHEN "patient - telemanas_id__age" BETWEEN 18 AND 45 THEN '18-45'
      WHEN "patient - telemanas_id__age" BETWEEN 46 AND 64 THEN '46-64'
      ELSE '65+'
      END AS Age_Bins,
      ROUND(COUNT(DISTINCT telemanas_id) * 100.0 / SUM(COUNT(DISTINCT telemanas_id)) OVER (), 1) AS Percentage
FROM Table
  WHERE
   "patient - telemanas_id__age" IS NOT NULL
    GROUP BY Age_Bins"""
        },
        {
            "question": "Call trends throughout the duration",
            "context": "Column - CreatedTime",
            "query": """SELECT
  CAST("source"."created_time" AS date) AS "created_time",
  COUNT(*) AS "count"
FROM
  Table
GROUP BY
  CAST("source"."created_time" AS date)
ORDER BY
  CAST("source"."created_time" AS date) ASC"""
        },
        {
            "question": "Busiest hour of the day",
            "context": "Column - CreatedTime, Callid",
            "query": """SELECT
  CAST(
    extract(
      hour
      from
        CAST("source"."created_time" AS timestamp)
    ) AS integer
  ) AS "created_time",
  count(distinct "source"."call_id") AS "count"
FROM
 Table
GROUP BY
  CAST(
    extract(
      hour
      from
        CAST("source"."created_time" AS timestamp)
    ) AS integer
  )
ORDER BY
  CAST(
    extract(
      hour
      from
        CAST("source"."created_time" AS timestamp)
    ) AS integer
  ) ASC"""
        },
        {
            "question": "Gender distribution of calls in the last 6 months",
            "context": "",
            "query": """SELECT
  "source"."gender" AS "gender",
  COUNT(*) AS "count"
FROM Table
WHERE
  (
    "source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-6 month'))
  )
  AND (
    "source"."created_time" < DATE_TRUNC('month', NOW())
  )
GROUP BY
  "source"."gender"
ORDER BY
  "source"."gender" ASC"""
        },
        {
            "question": "User role wise customer talk time with distribution across state",
            "context": "Columns - Statename, User_role, Customer talk time",
            "query": """SELECT
  "source"."user_id__user_role" AS "user_id__user_role",
  "source"."config_state - state_name" AS "config_state - state_name",
   CAST(AVG(EXTRACT(EPOCH FROM COALESCE(NULLIF(customertalktime, '0'), '00:00:00')::time) / 60) AS NUMERIC) AS average_talk_time_minutes
FROM
 Table
WHERE
  (
    "source"."created_time" >= DATE_TRUNC('month', (NOW() + INTERVAL '-1 month'))
  )
  AND (
    "source"."created_time" < DATE_TRUNC('month', NOW())
  )
GROUP BY
  "source"."user_id__user_role",
  "source"."config_state - state_name"
ORDER BY
  "source"."user_id__user_role" ASC,
  "source"."config_state - state_name" ASC"""
        }
    ]
    
    return training_data

def create_enhanced_training_data(original_data):
    """
    Create enhanced training data with variations and augmentations
    """
    enhanced_data = []
    
    for item in original_data:
        # Original example
        enhanced_data.append(item)
        
        # Create variations with different phrasings
        question_variations = create_question_variations(item["question"])
        for variation in question_variations:
            enhanced_data.append({
                "question": variation,
                "context": item["context"],
                "query": item["query"]
            })
    
    return enhanced_data

def create_question_variations(original_question):
    """
    Create variations of questions to augment training data
    """
    variations = []
    
    # Simple word replacements
    replacements = {
        "Give": ["Show", "Display", "Provide", "Get"],
        "distribution": ["breakdown", "analysis", "summary"],
        "calls": ["call data", "call records", "phone calls"],
        "wise": ["based", "by"],
        "average": ["avg", "mean"],
        "last": ["previous", "past"],
        "month": ["months"]
    }
    
    for original_word, replacement_words in replacements.items():
        if original_word.lower() in original_question.lower():
            for replacement in replacement_words:
                variation = original_question.replace(original_word, replacement)
                if variation != original_question:
                    variations.append(variation)
    
    return variations[:3]  # Limit to 3 variations per question

def fine_tune_model():
    """
    Fine-tune a pre-trained model on your text-to-SQL data
    """
    
    # Prepare data
    training_data = prepare_training_data()
    enhanced_data = create_enhanced_training_data(training_data)
    
    # Extract questions and queries
    questions = []
    queries = []
    
    for item in enhanced_data:
        # Combine question and context for better training
        if item["context"]:
            full_question = f"{item['question']} Context: {item['context']}"
        else:
            full_question = item["question"]
        
        questions.append(full_question)
        queries.append(item["query"])
    
    print(f"Total training examples: {len(questions)}")
    
    # Initialize tokenizer and model
    model_name = "t5-base"  # Good for text-to-SQL tasks
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    # Create dataset
    dataset = TextToSQLDataset(questions, queries, tokenizer)
    
    # Split into train/validation (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./text-to-sql-model",
        num_train_epochs=10,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=3,
    )
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # Train the model
    print("Starting training...")
    trainer.train()
    
    # Save the final model
    trainer.save_model("./final-text-to-sql-model")
    tokenizer.save_pretrained("./final-text-to-sql-model")
    
    print("Training completed!")
    return trainer, tokenizer, model

def test_trained_model(tokenizer, model):
    """
    Test the trained model with sample questions
    """
    test_questions = [
        "Show gender distribution for the current month",
        "What is the triage breakdown for emergency calls?",
        "Display call volume by state",
        "Age wise analysis of patients"
    ]
    
    print("\n" + "="*50)
    print("TESTING TRAINED MODEL")
    print("="*50)
    
    for question in test_questions:
        # Tokenize input
        inputs = tokenizer(
            question,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True
        )
        
        # Generate SQL
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=512,
                num_beams=4,
                early_stopping=True
            )
        
        # Decode output
        generated_sql = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"\nQuestion: {question}")
        print(f"Generated SQL: {generated_sql}")
        print("-" * 50)

def save_training_data_for_external_use():
    """
    Save training data in formats suitable for other training frameworks
    """
    training_data = prepare_training_data()
    enhanced_data = create_enhanced_training_data(training_data)
    
    # Save as JSON for general use
    with open('text_to_sql_training_data.json', 'w') as f:
        json.dump(enhanced_data, f, indent=2)
    
    # Save as CSV for pandas/sklearn
    df_data = []
    for item in enhanced_data:
        full_question = f"{item['question']} Context: {item['context']}" if item['context'] else item['question']
        df_data.append({
            'question': full_question,
            'sql_query': item['query']
        })
    
    df = pd.DataFrame(df_data)
    df.to_csv('text_to_sql_training_data.csv', index=False)
    
    print("Training data saved to:")
    print("- text_to_sql_training_data.json")
    print("- text_to_sql_training_data.csv")

if __name__ == "__main__":
    print("TEXT-TO-SQL MODEL TRAINING")
    print("=" * 40)
    
    choice = input("""
Choose an option:
1. Fine-tune T5 model with your data
2. Save training data for external use
3. Both

Enter choice (1-3): """).strip()
    
    if choice in ["1", "3"]:
        print("\nStarting model training...")
        trainer, tokenizer, model = fine_tune_model()
        test_trained_model(tokenizer, model)
    
    if choice in ["2", "3"]:
        print("\nSaving training data...")
        save_training_data_for_external_use()
    
    print("\nComplete!")