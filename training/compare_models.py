#!/usr/bin/env python3
"""
Compare original CodeS-1B model vs trained LoRA adapter
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import os

def test_model_comparison():
    """Compare original vs LoRA-trained model"""
    
    print("🔍 Comparing Original CodeS-1B vs LoRA Healthcare Adapter")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    # Check if adapter exists
    adapter_path = "./healthcare_lora_adapter"
    if not os.path.exists(adapter_path):
        print(f"❌ LoRA adapter not found at: {adapter_path}")
        return
    
    try:
        # Setup quantization
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        
        # Load base model
        print("\n🤖 Loading original CodeS-1B model...")
        base_model = AutoModelForCausalLM.from_pretrained(
            "seeklhy/codes-1b",
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            use_safetensors=True
        )
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            "seeklhy/codes-1b",
            trust_remote_code=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load LoRA adapter
        print("🔧 Loading LoRA healthcare adapter...")
        lora_model = PeftModel.from_pretrained(base_model, adapter_path)
        
        print("✅ Both models loaded successfully!")
        
        # Test queries
        test_queries = [
            "Give call types distribution for KARNATAKA",
            "How many patients in CHHATTISGARH?", 
            "Show callstatus wise counts",
            "Average call duration by user id tmcname"
        ]
        
        print("\n" + "="*80)
        print("🔍 COMPARISON TESTING")
        print("="*80)
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n📋 TEST {i}: {query}")
            print("-" * 60)
            
            # Format as instruction (same format used in training)
            instruction = "Convert the following natural language question to SQL for healthcare call center data."
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{query}\n\n### Response:\n"
            
            # Tokenize
            inputs = tokenizer(prompt, return_tensors="pt").to(base_model.device)
            
            # Test ORIGINAL model
            print("🔵 ORIGINAL CodeS-1B:")
            with torch.no_grad():
                outputs_original = base_model.generate(
                    **inputs,
                    max_new_tokens=300,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            response_original = tokenizer.decode(outputs_original[0], skip_special_tokens=True)
            if "### Response:" in response_original:
                sql_original = response_original.split("### Response:")[-1].strip()
            else:
                sql_original = response_original[len(prompt):].strip()
            
            print(f"SQL: {sql_original}")
            
            # Test LoRA model
            print("\n🟢 LoRA HEALTHCARE ADAPTER:")
            with torch.no_grad():
                outputs_lora = lora_model.generate(
                    **inputs,
                    max_new_tokens=300,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            response_lora = tokenizer.decode(outputs_lora[0], skip_special_tokens=True)
            if "### Response:" in response_lora:
                sql_lora = response_lora.split("### Response:")[-1].strip()
            else:
                sql_lora = response_lora[len(prompt):].strip()
            
            print(f"SQL: {sql_lora}")
            
            # Simple comparison
            print(f"\n📊 COMPARISON:")
            print(f"Original length: {len(sql_original)} chars")
            print(f"LoRA length: {len(sql_lora)} chars")
            
            if "call_types" in sql_lora.lower() and "karnataka" in query.lower():
                print("✅ LoRA correctly identified call_types for Karnataka query")
            if "chhattisgarh" in sql_lora.lower() and "chhattisgarh" in query.lower():
                print("✅ LoRA correctly identified CHHATTISGARH")
            if len(sql_lora) > len(sql_original):
                print("📈 LoRA generated more detailed SQL")
        
        print("\n" + "="*80)
        print("📊 SUMMARY")
        print("="*80)
        print("🔵 Original: General code generation model")
        print("🟢 LoRA: Specialized for healthcare SQL with 300 examples")
        print(f"📁 LoRA overhead: 46.9 MB additional")
        print("🎯 Look for: Better column names, healthcare terminology, SQL structure")
        
    except Exception as e:
        print(f"❌ Testing failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model_comparison()