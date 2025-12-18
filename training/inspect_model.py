#!/usr/bin/env python3
"""
Inspect CodeS-1B model structure to find correct target modules for LoRA
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def inspect_model():
    """Inspect CodeS-1B model structure"""
    
    print("🔍 Inspecting CodeS-1B model structure...")
    
    # Setup quantization for inspection
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        "seeklhy/codes-1b",
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.float16,
        use_safetensors=True
    )
    
    print("\n📋 Model Architecture:")
    print(model)
    
    print("\n🎯 Available modules for LoRA targeting:")
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and len(list(module.parameters())) > 0:
            print(f"  {name}: {type(module).__name__}")
    
    print("\n🔍 Looking for attention and MLP layers...")
    attention_modules = []
    mlp_modules = []
    
    for name, module in model.named_modules():
        module_type = type(module).__name__
        if 'attention' in name.lower() or any(x in module_type.lower() for x in ['attention', 'attn']):
            attention_modules.append(name)
        elif any(x in name.lower() for x in ['mlp', 'feed_forward', 'ffn']):
            mlp_modules.append(name)
        elif any(x in module_type.lower() for x in ['linear', 'dense']):
            if any(x in name for x in ['q_', 'k_', 'v_', 'o_', 'query', 'key', 'value', 'output']):
                attention_modules.append(name)
            elif any(x in name for x in ['up_', 'down_', 'gate_', 'intermediate', 'dense']):
                mlp_modules.append(name)
    
    print(f"\n🎯 Potential attention modules: {attention_modules[:5]}")  # Show first 5
    print(f"🎯 Potential MLP modules: {mlp_modules[:5]}")  # Show first 5
    
    # Extract common patterns
    if attention_modules:
        attention_patterns = set()
        for name in attention_modules:
            parts = name.split('.')
            if len(parts) > 1:
                attention_patterns.add(parts[-1])  # Last part (module name)
        print(f"\n✅ Attention module patterns: {sorted(attention_patterns)}")
    
    if mlp_modules:
        mlp_patterns = set()
        for name in mlp_modules:
            parts = name.split('.')
            if len(parts) > 1:
                mlp_patterns.add(parts[-1])  # Last part (module name)
        print(f"✅ MLP module patterns: {sorted(mlp_patterns)}")

if __name__ == "__main__":
    inspect_model()