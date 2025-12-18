import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from NL_2_GRPAH.convert_queries_to_indian_information import HealthcareEntityExtractor
from NL_2_GRPAH.few_shot_selector import FewShotSelector





class LLMHandler:
    def __init__(self, model_name="seeklhy/codes-1b", url=None):
        self.model_name = model_name
        self.url = url
        print(f"Loading {model_name}...")
        
        # 🔒 Check PyTorch version for security vulnerability (CVE-2025-32434)
        torch_version = torch.__version__
        # 🔍 PyTorch version: {torch_version}
        
        # Handle dev versions and security checks
        if "dev" in torch_version:
            print("🔧 Development PyTorch version detected")
            print("💡 May need special handling for model loading")
        
        # Parse version numbers
        try:
            version_parts = torch_version.replace('dev', '').split('.')[:2]
            major, minor = map(int, version_parts)
            if major < 2 or (major == 2 and minor < 6):
                print("⚠️  WARNING: PyTorch version may have security vulnerabilities")
                print("💡 Recommended: Upgrade to stable PyTorch 2.6+")
            else:
                print("✅ PyTorch version should support secure loading")
        except:
            print("⚠️  Could not parse PyTorch version - proceeding with caution")
        
        # Load CodeS-1B directly from HuggingFace with GPU optimization
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 🚀 FORCE GPU USAGE for better performance
        if torch.cuda.is_available():
            print(f"🎮 GPU detected: {torch.cuda.get_device_name(0)}")
            print(f"🎮 GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        else:
            print("⚠️ No GPU available, falling back to CPU")
        
        # 🔒 SECURITY FIX: Force safetensors to avoid CVE-2025-32434
        print("🔒 Loading model with safetensors (secure method)...")
        
        # 🔒 SECURE MODEL LOADING: Allow downloads but force safetensors
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map=None,  # 🔧 Don't use auto - causes device conflicts

                use_safetensors=True,  # ✅ FORCE safetensors - no torch.load
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                attn_implementation="eager"  # 🔧 Use eager attention (no flash_attn needed)
            )
            print("✅ Model loaded securely with safetensors")
            
        except Exception as e:
            print(f"⚠️ Secure loading with eager attention failed: {e}")
            
            # Second try: Most basic safe loading
            try:
                print("🔧 Trying most basic safe loading...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    trust_remote_code=True,
                    use_safetensors=True,  # Still force safetensors
                    low_cpu_mem_usage=True
                )
                print("✅ Model loaded with basic method")
                
            except Exception as e2:
                print(f"❌ All secure loading methods failed: {e2}")
                print("� SECURITY ISSUE: Cannot load model safely")
                print("💡 Solutions:")
                print("   1. Upgrade PyTorch: pip install torch>=2.6.0")
                print("   2. Ensure model has safetensors files")
                print("   3. Check internet connection for downloads")
                raise e2
        
        # 🎯 Manual GPU placement for consistent device handling
        if torch.cuda.is_available():
            self.model = self.model.cuda()
            print(f"✅ Model moved to GPU: {torch.cuda.get_device_name(0)}")
            print("🎮 Using single GPU placement for device consistency")
        
        self.device = next(self.model.parameters()).device
        print(f"🎮 Model device: {self.device}")
        
        # Try to load LoRA healthcare adapter (V7)
        try:
            from peft import PeftModel
            import os
            
            # Path to the new V7 adapter
            adapter_v7_path = os.path.join(os.path.dirname(__file__), "..", "training", "healthcare_lora_adapter_v7")
            
            if os.path.exists(adapter_v7_path):
                print(f"🔧 Loading LoRA healthcare adapter V7 from {adapter_v7_path}...")
                self.model = PeftModel.from_pretrained(self.model, adapter_v7_path)
                print("✅ LoRA healthcare adapter V7 loaded successfully!")
                print("🚀 Using fine-tuned model for better SQL generation")
            else:
                print("📝 No LoRA adapter found, using original CodeS-1B model")
        except Exception as e:
            print(f"❌ Failed to load LoRA adapter: {e}")
            print("📝 Using original CodeS-1B model")

        print("✅ CodeS-1B loaded successfully!")
        
        # Initialize entity extractor for both modes
        self.entity_extractor = HealthcareEntityExtractor()
        
        # Initialize few-shot selector
        try:
            self.few_shot_selector = FewShotSelector()
            print("✅ Few-shot example selector initialized!")
        except Exception as e:
            print(f"⚠️ Could not load few-shot selector: {e}")
            self.few_shot_selector = None
    

    
    def query_sql(self, user_query: str, schema_hint: str) -> str:
        # Few-shot learning approach with dynamic example selection
        print("🎯 Using few-shot learning with dynamic example selection...")
        # Use existing extractor instead of creating new one
        # hi = HealthcareEntityExtractor() 
        
        # Extract state directly from user query using BART entity extraction
        state_name = self._extract_state_directly(user_query)
            
        # Process entity extraction 
        quered = self.entity_extractor.interactive_entity_extraction(user_query)
        
        # If we have directly extracted state, ensure it's prioritized
        extracted_info = quered
        if state_name:
            print(f"Using directly extracted state: {state_name}")
            # Use the directly extracted state name, but keep other extracted entities
            if "State:" in quered:
                parts = quered.split("State:")
                if len(parts) > 1:
                    # Replace the state part while keeping everything else
                    extracted_info = parts[0] + f"State: {state_name}"
            else:
                # Add state if not present
                extracted_info = quered + f"\nState: {state_name}"
                
        # Add useful context about state to the user query to help the LLM
        enhanced_query = user_query
        if state_name and state_name.lower() not in user_query.lower():
            enhanced_query = f"{user_query} in {state_name}"
            print(f"Enhanced query: {enhanced_query}")
        else:
            enhanced_query = user_query

        # 🚀 FORCE STATE INSTRUCTION
        # If BART detected a state, we explicitly tell the model to use it
        state_instruction = ""
        if state_name:
             state_instruction = f"CRITICAL: The user is asking about '{state_name}'. You MUST include `config_state_-_state_name` = '{state_name}' in your WHERE clause."

        # Get few-shot examples if selector is available
        # few_shot_examples = ""
        # if self.few_shot_selector:
        #     try:
        #         examples = self.few_shot_selector.select_examples(enhanced_query, n_examples=5)
        #         print(f"📚 Selected {len(examples)} relevant examples for few-shot learning")
                
        #         few_shot_examples = "\n🎓 LEARN FROM THESE EXAMPLES:\n\n"
        #         for i, ex in enumerate(examples, 1):
        #             few_shot_examples += f"Example {i}:\n"
        #             few_shot_examples += f"Question: {ex['question']}\n"
        #             few_shot_examples += f"SQL: {ex['sql']}\n\n"
        #     except Exception as e:
        #         print(f"⚠️ Could not select few-shot examples: {e}")

        prompt = (
            f"You are an expert SQL assistant for healthcare call data analysis. "
            f"Convert the following natural language question into a syntactically correct SQL query.\n\n"

            f"IMPORTANT: You need to give ONLY the exact SQL command needed for the current question. "
            f"Do not include any previous conversations, results, or additional SQL statements. "
            f"Do not include any text like 'Question:', 'Result:', or previous answers. "
            f"Return ONLY a single valid SQL statement without any additional text.\n\n"

            # f"{few_shot_examples}"

            f"HEALTHCARE DATABASE SCHEMA (table: table1):\n"
            f"Basic Info: call_id, user_id, campaign_id, phone_no, created_time\n"
            f"Call Data: call_types, callstatus, call_duration, call_start_time, call_end_time\n"
            f"Healthcare: triage (medical assessment: Routine/Emergency/Information/Prank), telemanasid, dispositioncode, transferredto\n"
            f"Patient Info: `patient_-_telemanas_id__age`, `patient_-_telemanas_id__city`, `patient_-_telemanas_id__region`\n"
            f"LOCATION COLUMNS: `config_state_-_state_name` (PRIMARY for states like CHHATTISGARH/MAHARASHTRA), district_name\n"
            f"User Info: `user_id__tmcname`, `user_id__statename`, `user_id__user_role`\n"
            f"Demographics: gender, individual_calling\n"
            f"Quality: incomplete_closure, call_unsuccess_reason, prank_type\n\n"

            f"CRITICAL COLUMN USAGE:\n"
            f"- For STATE filtering: `config_state_-_state_name` = 'STATE_NAME' (PRIMARY STATE COLUMN)\n"
            f"- For MEDICAL triage: triage = 'Routine'/'Emergency'/'Information'/'Prank' (NEVER use for states!)\n"
            f"- For patient age: `patient_-_telemanas_id__age`\n"
            f"- For TMC info: `user_id__tmcname`\n"
            f"- For call types: call_types\n"
            f"- For patient count: COUNT(telemanasid)\n"
            f"- For gender: gender\n"
            f"- For districts: district_name\n\n"

            f"QUERY TYPE PATTERNS:\n"
            f"- 'show calls' / 'call taken' / 'calls from' → SELECT call_id FROM table1 WHERE...\n"
            f"- 'count calls' / 'how many calls' → SELECT COUNT(call_id) FROM table1 WHERE...\n"
            f"- 'show patients' / 'patient from' → SELECT telemanasid FROM table1 WHERE...\n"
            f"- 'count patients' / 'how many patients' → SELECT COUNT(telemanasid) FROM table1 WHERE...\n"
            f"- 'calls handled by counsellor' / 'calls picked up' → use user_id column\n"
            f"- 'patient called' / 'caller from' → use telemanasid column\n\n"

            f"IMPORTANT:\n"
            f"- CRITICAL: The table name is 'table1' NOT 'calls'\n"
            f"- ALWAYS use FROM table1 in all queries\n"
            f"- NEVER use triage for geographic filtering - triage is for medical assessment only!\n"
            f"- For state/location queries: ALWAYS use `config_state_-_state_name` column\n"
            f"- triage contains: 'Routine', 'Emergency', 'Information', 'Prank' (NO state names!)\n"
            f"- `config_state_-_state_name` contains: 'CHHATTISGARH', 'MAHARASHTRA', 'KARNATAKA', etc.\n"
            f"- For visualization queries, NEVER use SELECT DISTINCT. "
            f"- ALWAYS use GROUP BY with COUNT for proper data aggregation.\n"
            f"- Indian state names should be in ALL CAPS (e.g., 'MAHARASHTRA', 'KARNATAKA', 'CHHATTISGARH').\n"
            f"- When matching state names, always use EXACT matches like `config_state_-_state_name` = 'MAHARASHTRA'.\n"
            f"- CRITICAL: ALWAYS wrap column names with hyphens or spaces in BACKTICKS, for example: `patient_-_telemanas_id__age`. Without backticks, SQL will interpret it as a subtraction operation and fail.\n"
            f"- NEVER FORGET BACKTICKS around column names with hyphens: `patient_-_telemanas_id__age`, `user_id__tmcname`\n\n"
            f"{state_instruction}\n"

            f"EXAMPLES:\n"
            f"- 'show calls taken from Karnataka' → SELECT call_id FROM table1 WHERE `config_state_-_state_name` = 'KARNATAKA'\n"
            f"- 'count calls from Karnataka' → SELECT COUNT(call_id) FROM table1 WHERE `config_state_-_state_name` = 'KARNATAKA'\n"
            f"- 'show patients from Karnataka' → SELECT telemanasid FROM table1 WHERE `config_state_-_state_name` = 'KARNATAKA'\n"
            f"- 'calls handled by counsellor' → SELECT call_id FROM table1 WHERE user_id__user_role = 'Counsellor'\n\n"

            f"IMPORTANT FOR COUNTING:\n"
            f"- ALWAYS use COUNT(telemanasid) instead of COUNT(*) for accurate patient counts\n"
            f"- For unique patient counts, use COUNT(DISTINCT telemanasid)\n"
            f"- Each telemanas_id represents a unique patient/record\n\n"

            f"Database Schema:\n{schema_hint}\n"
            f"Below is the processed data from user query:  {extracted_info}\n"
            f"Question: {enhanced_query}\nSQL:"
            )
        
        
        # 🎮 GPU-optimized tokenization and device management
        inputs = self.tokenizer.encode(prompt, return_tensors="pt")
        
        # Ensure inputs are on the same device as model
        inputs = inputs.to(self.device)
        print(f"🎮 Generation device: Model={self.device}, Inputs={inputs.device}")
        
        # 🚀 GPU-optimized generation with memory management
        with torch.no_grad():
            # Clear GPU cache before generation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            outputs = self.model.generate(
                inputs,
                max_length=inputs.shape[1] + 100,  # ⚡ Reduced for RTX 3050 memory
                temperature=0.1,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1,
                use_cache=True,  # Enable KV caching for speed
                num_beams=1,  # ⚡ Reduce beams for memory efficiency
                attention_mask=None  # Let model handle attention
            )
            
            # Clear cache after generation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Decode response
        response = self.tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
        
        # Clean up response - extract only the SQL statement
        sql_response = response.strip()
        
        # Stop at first semicolon (end of SQL statement)
        if ';' in sql_response:
            sql_response = sql_response.split(';')[0] + ';'
        
        # Remove any content after newlines that might be additional examples
        if '\n' in sql_response and 'SELECT' in sql_response:
            lines = sql_response.split('\n')
            # Keep only lines that are part of the SQL statement
            sql_lines = []
            for line in lines:
                if line.strip() and not any(phrase in line.lower() for phrase in ['state:', 'question:', 'response:']):
                    sql_lines.append(line)
                else:
                    break  # Stop at non-SQL content
            sql_response = '\n'.join(sql_lines)
        
        # Remove markdown code blocks if present
        triple_backticks = chr(96) + chr(96) + chr(96)  # Creates ```
        sql_marker = triple_backticks + "sql"
        
        if sql_marker in sql_response:
            parts = sql_response.split(sql_marker)
            if len(parts) > 1:
                sql_response = parts[1].split(triple_backticks)[0].strip()
        elif triple_backticks in sql_response:
            parts = sql_response.split(triple_backticks)
            if len(parts) > 1:
                sql_response = parts[1].strip()
                
        # CRITICAL FIX: Replace incorrect table and column names from LoRA training
        sql_response = sql_response.replace("FROM calls", "FROM table1")
        sql_response = sql_response.replace("from calls", "from table1")
        sql_response = sql_response.replace("JOIN calls", "JOIN table1")
        sql_response = sql_response.replace("join calls", "join table1")
        
        # Fix incorrect column names learned during training - be more specific to avoid double replacement
        import re
        
        # First, standardize any existing config_state variations to a temporary placeholder
        sql_response = sql_response.replace('`config_state_-_state_name`', 'TEMP_STATE_COLUMN')
        sql_response = sql_response.replace('`config_state - state_name`', 'TEMP_STATE_COLUMN')
        sql_response = sql_response.replace('"config_state - state_name"', 'TEMP_STATE_COLUMN')
        sql_response = sql_response.replace("'config_state - state_name'", 'TEMP_STATE_COLUMN')
        sql_response = sql_response.replace('config_state - state_name', 'TEMP_STATE_COLUMN')
        sql_response = sql_response.replace('config_state_-_state_name', 'TEMP_STATE_COLUMN')
        
        # Now replace any remaining state_name with the correct format
        sql_response = sql_response.replace('state_name', '`config_state_-_state_name`')
        
        # Finally, restore the standardized column name (using actual database column name)
        sql_response = sql_response.replace('TEMP_STATE_COLUMN', '`config_state_-_state_name`')
        sql_response = sql_response.replace("`patient - telemanas_id__", "`patient_-_telemanas_id__")
        sql_response = sql_response.replace("\"patient - telemanas_id__", "\"`patient_-_telemanas_id__")
        
        # CRITICAL: Fix triage/state confusion - use BART to identify state names
        # We use the state_name already extracted by BART at the start of the function
        potential_states = []
        if state_name:
            potential_states.append(state_name)
            
        # Also check generic entities just in case (backup)
        entities = self.entity_extractor.extract_entities(user_query)
        if entities and 'entities' in entities:
            for entity in entities['entities']:
                if entity.get('entity_type') == 'LOCATION' or entity.get('type') == 'LOCATION':
                    potential_states.append(entity.get('text', '').upper())
        
        # Process each potential state
        for current_state in set(potential_states):
            if current_state:
                # Fix triage = 'STATE' to `config_state_-_state_name` = 'STATE'
                sql_response = re.sub(
                    rf'triage\s*=\s*[\'\"]{re.escape(current_state)}[\'\"]\s*', 
                    f'`config_state_-_state_name` = \'{current_state}\'', 
                    sql_response, 
                    flags=re.IGNORECASE
                )
                # Fix "triage" = 'STATE' to `config_state_-_state_name` = 'STATE' 
                sql_response = re.sub(
                    rf'\"triage\"\s*=\s*[\'\"]{re.escape(current_state)}[\'\"]\s*',
                    f'`config_state_-_state_name` = \'{current_state}\'', 
                    sql_response, 
                    flags=re.IGNORECASE
                )
                # Fix lowercase state names
                sql_response = re.sub(
                    rf'triage\s*=\s*[\'\"]({re.escape(current_state.lower())})[\'\"]\s*',
                    f'`config_state_-_state_name` = \'{current_state}\'', 
                    sql_response, 
                    flags=re.IGNORECASE
                )
        
                # 🚀 FORCE INJECT STATE FILTER IF MISSING
                # If we detected a state in the user query but it's missing from the SQL, force it in!
                state_col = "`config_state_-_state_name`"
                state_val = f"'{current_state}'"
                
                # Check if state is already in the query (case-insensitive check)
                # We check if the state name appears in the SQL (ignoring case)
                if current_state not in sql_response.upper():
                    print(f"⚠️ State '{current_state}' missing from SQL - Forcing injection!")
                    
                    # Handle WHERE clause injection
                    if "WHERE" in sql_response.upper():
                        # Insert AND condition after WHERE
                        # We need to be careful not to break the query structure
                        # Safest bet: Append to the end of WHERE clause, before GROUP BY/ORDER BY
                        
                        parts = re.split(r'(GROUP BY|ORDER BY|LIMIT)', sql_response, flags=re.IGNORECASE)
                        main_query = parts[0].strip()
                        # Remove trailing semicolon from main query if present
                        if main_query.endswith(';'):
                            main_query = main_query[:-1]
                            
                        suffix = "".join(parts[1:]) if len(parts) > 1 else ""
                        
                        # Add the state filter
                        new_main = f"{main_query} AND {state_col} = {state_val}"
                        
                        # Re-add semicolon if it was there or if suffix is empty
                        if not suffix and not new_main.endswith(';'):
                             new_main += ';'
                             
                        sql_response = f"{new_main} {suffix}".strip()
                    else:
                        # No WHERE clause, add one
                        # Check for GROUP BY/ORDER BY
                        parts = re.split(r'(GROUP BY|ORDER BY|LIMIT)', sql_response, flags=re.IGNORECASE)
                        main_query = parts[0].strip()
                        # Remove trailing semicolon
                        if main_query.endswith(';'):
                            main_query = main_query[:-1]
                            
                        suffix = "".join(parts[1:]) if len(parts) > 1 else ""
                        
                        new_main = f"{main_query} WHERE {state_col} = {state_val}"
                        
                        # Re-add semicolon
                        if not suffix and not new_main.endswith(';'):
                             new_main += ';'

                        sql_response = f"{new_main} {suffix}".strip()

        # Fix common column name hallucinations
        sql_response = sql_response.replace("callstarttime", "call_start_time")
        sql_response = sql_response.replace("callendtime", "call_end_time")
        
        return sql_response.strip()
    

    
    def query_sql_for_graph1(self):
        pass

    def _extract_state_directly(self, query):
        """
        Extract state name from the query using BART entity extraction.
        BART handles state/location classification, eliminating the need for hardcoded mappings.
        """
        # Use BART entity extraction for state/location identification
        # This replaces the previous hardcoded approach with AI-based classification
        entities = self.entity_extractor.extract_entities(query)
        
        # Check for direct 'state' key (new format from HealthcareEntityExtractor)
        if isinstance(entities, dict):
            if 'state' in entities and entities['state']:
                return entities['state'].upper()
                
        # Fallback to old format (list of entities) just in case
        if entities and 'entities' in entities:
            for entity in entities['entities']:
                if entity.get('entity_type') == 'LOCATION' or entity.get('type') == 'LOCATION':
                    location_text = entity.get('text', '').upper()
                    # Return the first location entity found
                    # BART's classification should handle state identification
                    if location_text:
                        return location_text
        
        return None

if __name__ == "__main__":
    llm = LLMHandler()
    print(llm.query_sql("List all users", "Table users: id (int), name (text)"))
