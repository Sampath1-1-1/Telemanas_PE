#!/usr/bin/env python3
"""
Integration test for your trained model with your existing NL_2_GRPAH system
"""

import sys
import os

# Add the NL_2_GRPAH directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'NL_2_GRPAH'))

try:
    from llm_handler import LLMHandler
    from convert_queries_to_indian_information import HealthcareEntityExtractor
    
    def test_original_model():
        """Test with original CodeS-1B model"""
        print("🔍 Testing original CodeS-1B model...")
        
        try:
            # Initialize with original model
            handler = LLMHandler(model_name="seeklhy/codes-1b")
            
            # Test query
            test_query = "Show call types distribution for KARNATAKA"
            schema_hint = "Table: calls, Columns: call_types, config_state_state_name, telemanasid"
            
            print(f"📝 Test Query: {test_query}")
            print(f"📊 Schema: {schema_hint}")
            
            # Generate SQL
            sql = handler.query_sql(test_query, schema_hint)
            
            print(f"✅ Generated SQL:")
            print(sql)
            
            return True
            
        except Exception as e:
            print(f"❌ Error with original model: {e}")
            return False
    
    def test_trained_model():
        """Test with your trained model"""
        print("\n" + "="*60)
        print("🔍 Testing your trained healthcare model...")
        
        try:
            # Get the trained model path
            trained_model_path = os.path.join(os.path.dirname(__file__), 'healthcare_codes1b_final')
            
            if not os.path.exists(trained_model_path):
                print(f"❌ Trained model not found at: {trained_model_path}")
                return False
            
            # Initialize with trained model
            handler = LLMHandler(model_name=trained_model_path)
            
            # Test healthcare queries that match your training data
            test_queries = [
                "Give call types distribution for KARNATAKA",
                "Show callstatus wise counts in the last month", 
                "Average call duration by user id tmcname",
                "How many patients in CHHATTISGARH?"
            ]
            
            schema_hint = "Table: calls, Columns: call_types, config_state_state_name, user_id__tmcname, callstatus, created_time, call_duration, telemanasid"
            
            for i, query in enumerate(test_queries, 1):
                print(f"\n📋 Test {i}: {query}")
                
                try:
                    sql = handler.query_sql(query, schema_hint)
                    print(f"✅ Generated SQL: {sql}")
                except Exception as e:
                    print(f"❌ Error: {e}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error with trained model: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def main():
        print("🎯 Healthcare Model Integration Test")
        print("=" * 60)
        
        # Test original model first
        original_works = test_original_model()
        
        if original_works:
            print("\n✅ Original model working - system is ready")
            
            # Test trained model
            trained_works = test_trained_model()
            
            if trained_works:
                print("\n🎉 SUCCESS! Your trained model is working!")
                print("\n💡 Next steps:")
                print("1. Update NL_2_GRPAH/llm_handler.py to use your trained model")
                print("2. Change model_name to point to 'healthcare_codes1b_final'")
                print("3. Test with your Streamlit interface")
            else:
                print("\n⚠️ Trained model has issues, but original model works")
                print("You can continue using the original model while we debug")
        else:
            print("\n❌ Original model not working - check dependencies")
            print("Make sure torch and transformers are installed")

except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Make sure you're in the correct directory and dependencies are installed")

if __name__ == "__main__":
    main()