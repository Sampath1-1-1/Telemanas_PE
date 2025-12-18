#!/usr/bin/env python3
"""
Test the trained LoRA adapter for healthcare SQL generation
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import os

def test_lora_adapter():
    """Test the trained LoRA adapter"""
    
    print("🧪 Testing LoRA Healthcare SQL Adapter")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    # Check if adapter exists
    adapter_path = "./healthcare_lora_adapter"
    if not os.path.exists(adapter_path):
        print(f"❌ LoRA adapter not found at: {adapter_path}")
        print("Please run train_lora_healthcare.py first")
        return
    
    try:
        # Setup quantization for inference
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        
        # Load base model
        print("\n🤖 Loading base model...")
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
        print("🔧 Loading LoRA adapter...")
        model = PeftModel.from_pretrained(base_model, adapter_path)
        
        print("✅ Model and adapter loaded successfully!")
        
        # Test queries
        test_queries = [
            "Give call types distribution for KARNATAKA",
            "How many patients in CHHATTISGARH?",
            "Show callstatus wise counts",
            "Average call duration by user id tmcname"
        ]
        
        print("\n🔍 Testing healthcare SQL generation...")
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n--- Test {i} ---")
            print(f"Query: {query}")
            
            # Format as instruction
            instruction = "Convert the following natural language question to SQL for healthcare call center data."
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{query}\n\n### Response:\n"
            
            # Tokenize
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
            # Generate
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=500,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            # Decode response
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract just the SQL part
            if "### Response:" in response:
                sql_response = response.split("### Response:")[-1].strip()
            else:
                sql_response = response[len(prompt):].strip()
            
            print(f"Generated SQL: {sql_response}")
        
        print("\n✅ Testing completed successfully!")
        print("\n📊 LoRA Adapter Stats:")
        
        # Calculate adapter size
        adapter_size = sum(
            os.path.getsize(os.path.join(adapter_path, f))
            for f in os.listdir(adapter_path)
        ) / (1024 * 1024)  # Convert to MB
        
        print(f"📁 Adapter size: {adapter_size:.1f} MB")
        print(f"💾 Memory saving: ~{2200 - adapter_size:.0f} MB vs full fine-tune")
        
    except Exception as e:
        print(f"❌ Testing failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_lora_adapter()