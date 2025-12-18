#!/usr/bin/env python3
"""
Fresh LoRA Fine-tuning for Healthcare SQL Generation - V7 Dataset
MASSIVE 10,800 examples dataset - 6x larger than V5!
Optimized for RTX 3050 4GB VRAM
"""

import json
import torch
import os
import shutil
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
import gc

def clean_old_adapters():
    """Remove old LoRA adapters to start fresh"""
    old_adapters = ["healthcare_lora_adapter", "healthcare_lora_adapter_v5", "healthcare_lora_adapter_v7"]
    
    for adapter_path in old_adapters:
        if os.path.exists(adapter_path):
            print(f"🗑️ Removing old adapter: {adapter_path}")
            shutil.rmtree(adapter_path)
            print(f"✅ {adapter_path} removed")
    
    print("📝 Starting completely fresh with V7 dataset")

def load_training_data_v7(json_file):
    """Load and format the massive V7 training data"""
    print(f"📊 Loading MASSIVE V7 training data from {json_file}")
    
    with open(json_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    print(f"🚀 Loaded {len(raw_data)} training examples (MASSIVE DATASET!)")
    
    formatted_data = []
    for item in raw_data:
        # The V7 format: {"instruction": "...", "output": "..."}
        instruction = item['instruction']
        sql_output = item['output']
        
        # Create instruction format optimized for CodeS-1B
        formatted_text = f"### Instruction:\n{instruction}\n\n### Response:\n{sql_output}<|endoftext|>"
        
        formatted_data.append({
            'text': formatted_text,
            'instruction': instruction,
            'output': sql_output
        })
    
    print(f"✅ Formatted {len(formatted_data)} examples for training")
    print(f"📈 Dataset scale: {len(formatted_data)} examples (6x larger than V5!)")
    return formatted_data

def setup_model_and_tokenizer():
    """Setup model with 4-bit quantization for RTX 3050"""
    
    print("🚀 Setting up CodeS-1B model with 4-bit quantization...")
    
    # 4-bit quantization config for 4GB VRAM - optimized for massive dataset
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    model_name = "seeklhy/codes-1b"
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model with quantization
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.float16,  # Fixed: use dtype instead of torch_dtype
        use_safetensors=True  # Force safetensors to avoid torch.load security issues
    )
    
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    
    print("✅ Model and tokenizer loaded successfully")
    return model, tokenizer

def setup_lora_config():
    """Setup LoRA configuration for CodeS-1B - optimized for massive dataset"""
    lora_config = LoraConfig(
        r=16,  # Rank - balance between performance and VRAM
        lora_alpha=32,  # Alpha parameter
        target_modules=[
            "c_attn",  # CodeS-1B attention modules
            "c_proj",  # CodeS-1B projection modules  
            "c_fc"     # CodeS-1B feed-forward modules
        ],
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    print("✅ LoRA config created for massive V7 training")
    return lora_config

def tokenize_data(examples, tokenizer, max_length=512):
    """Tokenize the training data"""
    
    # Tokenize all texts
    result = tokenizer(
        examples['text'],
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None
    )
    
    # For causal LM, labels are the same as input_ids
    result["labels"] = result["input_ids"].copy()
    
    return result

def main():
    print("🔥 Starting MASSIVE V7 LoRA Fine-tuning for Healthcare SQL")
    print("🚀 10,800 examples - 6x larger than V5 dataset!")
    print("=" * 65)
    
    # Step 1: Clean old adapters
    clean_old_adapters()
    
    # Step 2: Load massive V7 training data
    training_data = load_training_data_v7("lora_sql_sqlite_v7_train_unique.json")
    
    # Step 3: Setup model and tokenizer
    model, tokenizer = setup_model_and_tokenizer()
    
    # Step 4: Setup LoRA
    lora_config = setup_lora_config()
    model = get_peft_model(model, lora_config)
    
    # Print model info
    model.print_trainable_parameters()
    
    # Step 5: Create dataset
    print("📊 Creating MASSIVE training dataset...")
    dataset = Dataset.from_list(training_data)
    tokenized_dataset = dataset.map(
        lambda x: tokenize_data(x, tokenizer),
        batched=True,
        remove_columns=dataset.column_names
    )
    
    print(f"✅ MASSIVE dataset created with {len(tokenized_dataset)} examples")
    
    # Step 6: Setup training arguments for RTX 3050 with massive dataset
    training_args = TrainingArguments(
        output_dir="healthcare_lora_adapter_v7",
        num_train_epochs=3,  # 3 Epochs for better convergence
        per_device_train_batch_size=1,  # Small batch for 4GB VRAM
        gradient_accumulation_steps=4,  # Simulate larger batch
        warmup_steps=100,  # More warmup for massive dataset
        # max_steps=1000,  # REMOVED: Let epochs control training duration
        learning_rate=2e-4,  # Standard LoRA learning rate
        fp16=True,  # Use FP16 to save VRAM
        logging_steps=10,  # Frequent logging
        save_strategy="steps",
        save_steps=200,  # Save every 200 steps
        eval_strategy="no",
        optim="paged_adamw_8bit",  # ⚡ OPTIMIZED: Saves VRAM!
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        gradient_checkpointing=True,  # Save VRAM at cost of speed
        dataloader_num_workers=0,  # Avoid multiprocessing issues
        report_to=None,  # Disable wandb/tensorboard
        save_total_limit=3,  # Keep only 3 checkpoints
    )
    
    # Step 7: Setup data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        return_tensors="pt",
        pad_to_multiple_of=8
    )
    
    # Step 8: Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    # Step 9: Start training
    print("🚀 Starting MASSIVE V7 training...")
    print(f"Model parameters: {model.num_parameters():,}")
    print(f"Training examples: {len(training_data):,}")
    print(f"Dataset scale: 6x larger than V5!")
    
    # Clear cache before training
    torch.cuda.empty_cache()
    gc.collect()
    
    try:
        # Train the model
        trainer.train()
        
        # Save the final model
        print("💾 Saving final V7 model...")
        trainer.save_model("healthcare_lora_adapter_v7")
        tokenizer.save_pretrained("healthcare_lora_adapter_v7")
        
        print("🎉 MASSIVE V7 Training completed successfully!")
        print(f"📁 Model saved to: healthcare_lora_adapter_v7")
        
        # Model size info
        adapter_size = sum(os.path.getsize(os.path.join("healthcare_lora_adapter_v7", f)) 
                          for f in os.listdir("healthcare_lora_adapter_v7") 
                          if os.path.isfile(os.path.join("healthcare_lora_adapter_v7", f)))
        print(f"📏 V7 Adapter size: {adapter_size / (1024*1024):.1f} MB")
        print(f"🚀 Trained on {len(training_data):,} examples (6x improvement!)")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        raise e
    
    finally:
        # Cleanup
        torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    main()