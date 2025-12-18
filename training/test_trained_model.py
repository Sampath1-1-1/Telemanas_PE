#!/usr/bin/env python3
"""
Test script for your trained CodeS-1B healthcare model
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import time

class HealthcareCodeS1BTester:
    def __init__(self, model_path="healthcare_codes1b_final"):
        print("🔍 Loading your trained CodeS-1B model...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
        
        device = "GPU" if torch.cuda.is_available() else "CPU"
        print(f"✅ Model loaded successfully on {device}")
    
    def generate_sql(self, question, context=""):
        """Generate SQL for a healthcare query"""
        
        # Format the prompt like your training data
        prompt = f"""<|system|>You are an expert SQL assistant for healthcare call center data. Generate accurate SQL queries using the exact column names provided in the context.

<|user|>Context: {context}
Question: {question}

<|assistant|>"""

        # Tokenize the prompt
        inputs = self.tokenizer(prompt, return_tensors="pt")
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_new_tokens=200,
                temperature=0.1,  # Low temperature for more deterministic output
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode and extract SQL
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the SQL part (after <|assistant|>)
        if "<|assistant|>" in response:
            sql = response.split("<|assistant|>")[-1].strip()
            return sql
        
        return response
    
    def test_healthcare_queries(self):
        """Test with healthcare queries similar to your training data"""
        
        test_cases = [
            {
                "question": "Give call types distribution for KARNATAKA",
                "context": "call_types, config_state - state_name"
            },
            {
                "question": "Show callstatus wise counts in the last month",
                "context": "callstatus, created_time"
            },
            {
                "question": "Average call duration by user id tmcname",
                "context": "user_id__tmcname, call_duration"
            },
            {
                "question": "How many patients in CHHATTISGARH?",
                "context": "telemanasid, config_state - state_name"
            },
            {
                "question": "Triage distribution for emergency calls",
                "context": "triage, call_types"
            }
        ]
        
        print("\n🧪 Testing your trained model with healthcare queries:\n")
        
        for i, test in enumerate(test_cases, 1):
            print(f"📋 Test {i}:")
            print(f"   Question: {test['question']}")
            print(f"   Context: {test['context']}")
            
            start_time = time.time()
            sql = self.generate_sql(test['question'], test['context'])
            end_time = time.time()
            
            print(f"   🔍 Generated SQL:")
            print(f"   {sql}")
            print(f"   ⏱️ Generation time: {end_time - start_time:.2f} seconds")
            print("-" * 80)

def main():
    print("🎯 Healthcare CodeS-1B Model Tester")
    print("=" * 50)
    
    try:
        # Initialize tester
        tester = HealthcareCodeS1BTester()
        
        # Run tests
        tester.test_healthcare_queries()
        
        print("\n✅ Testing completed!")
        print("\n💡 Your model was trained on 300 healthcare examples")
        print("💡 It should generate SQL with exact column names from your database")
        
        # Interactive testing
        print("\n🔄 Interactive Testing (type 'quit' to exit):")
        while True:
            question = input("\nEnter your healthcare question: ")
            if question.lower() in ['quit', 'exit', 'q']:
                break
                
            context = input("Enter context (column names): ")
            
            print("\n🔍 Generating SQL...")
            sql = tester.generate_sql(question, context)
            print(f"Generated SQL: {sql}")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure the model files are downloaded completely")

if __name__ == "__main__":
    main()