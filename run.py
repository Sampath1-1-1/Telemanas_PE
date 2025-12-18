import streamlit as st
from pathlib import Path
from NL_2_GRPAH.db_handler import DBHandler
from NL_2_GRPAH.llm_handler import LLMHandler
from NL_2_GRPAH.chat_manager import ChatManager
from NL_2_GRPAH.ui_manager import UIManager
import pandas as pd
import os
import time
import threading

# ✅ CRITICAL FIX: Global model instance to prevent multiple loads
_llm_handler = None
_loading_lock = threading.Lock()
_lock_file = Path("model_loading.lock")

def get_llm_handler():
    """Load and cache the LLM handler - loads only once globally with file lock"""
    global _llm_handler
    
    if _llm_handler is None:
        with _loading_lock:  # Thread lock
            if _llm_handler is None:  # Double-check after acquiring lock
                # File-based lock for multiple processes
                while _lock_file.exists():
                    print("⏳ Waiting for other process to finish loading model...")
                    time.sleep(2)
                
                try:
                    # Create lock file
                    _lock_file.touch()
                    print(f"🔄 Loading LLM Handler...")
                    
                    _llm_handler = LLMHandler()
                    print("✅ LLM Handler loaded and ready!")
                    
                except Exception as load_error:
                    st.error(f"❌ Failed to load LLM: {load_error}")
                    st.stop()
                finally:
                    # Always remove lock file
                    if _lock_file.exists():
                        _lock_file.unlink()
    
    return _llm_handler

# ✅ Also cache the DB handler 
@st.cache_resource  
def get_db_handler(_db_choice, _creds):
    """Cache database handler to avoid reconnections"""
    return DBHandler(_db_choice, _creds)

# ✅ CRITICAL: Use Streamlit session state for model caching
def get_session_llm():
    """Get LLM from Streamlit session state (prevents multiple loads)"""
    # Initialize handler if it doesn't exist
    if 'llm_handler' not in st.session_state:
        print(f"🔄 Initializing LLM in session state...")
        st.session_state.llm_handler = get_llm_handler()
    return st.session_state.llm_handler

def main():
    ui = UIManager()
    db_choice, creds = ui.get_user_inputs()

    db_handler = DBHandler(db_choice, creds)
    if db_handler.engine:
        ui.show_schema_sidebar(db_handler)
        
        # ✅ Initialize LLM handler early with progress indicator
        if 'llm_loaded' not in st.session_state:
            with st.spinner('🧠 Loading AI model...'):
                get_session_llm()  # This loads and caches safely with locks
                st.session_state.llm_loaded = True
            st.success('✅ AI model loaded and ready!')
            st.balloons()
        
        # Continue with sidebar info
        with st.sidebar:
            
            st.markdown("---")
            st.subheader("📊 System Info")
            st.info("Healthcare SQL Query Assistant")
            st.write("**Model:** CodeS-1B with LoRA V7")
            st.write("**Database:** SQLite Healthcare Data")
            st.write("**GPU:** NVIDIA GeForce RTX 3050")
            
            st.markdown("---")
            st.subheader("🩺 Healthcare Analytics")
            st.info("Ask questions about call types, patient data, geographic analysis, and more!")

    chat = ChatManager()
    
    # 🚀 Initialize session state to prevent page refreshes
    if 'query_results' not in st.session_state:
        st.session_state.query_results = None
    if 'last_query' not in st.session_state:
        st.session_state.last_query = ""
    if 'show_teaching_ui' not in st.session_state:
        st.session_state.show_teaching_ui = {}
    
    # Add a clear button to the main UI for better usability
    col1, col2 = st.columns([5, 1])
    with col2:
        # 🚀 REDUCED REFRESH: Only rerun when actually clearing
        if st.button("Clear Chat") and 'messages' in st.session_state:
            # Reset session state for messages and results
            st.session_state.messages = [
                {"role": "assistant", "content": "Hi! Ask me anything about your database."}
            ]
            st.session_state.query_results = None
            st.session_state.last_query = ""
            st.session_state.show_teaching_ui = {}
            # Clear all success messages
            for key in list(st.session_state.keys()):
                if key.startswith('teach_success_') or key.startswith('force_'):
                    del st.session_state[key]
            st.rerun()  # Only rerun when actually clearing
    
    chat.render()

    user_query = st.chat_input("Ask your database...")
    if user_query:

        file_path = 'pie_chart.png'
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"{file_path} deleted.")
        else:
            print(f"{file_path} does not exist.")

        chat.add_user_message(user_query)
        schema_hint = db_handler.get_schema_hint()
        
        # ✅ Use cached LLM handler (loads only once!)
        llm = get_session_llm()
        
        # Generate SQL query
        sql = llm.query_sql(user_query, schema_hint)
        
        # Clean the SQL to ensure only one statement is executed
        # Remove any "Result:" and everything after it
        if "Result:" in sql:
            sql = sql.split("Result:")[0].strip()
        
        # Remove any "Question:" and everything after it
        if "Question:" in sql:
            sql = sql.split("Question:")[0].strip()
            
        # Remove any trailing semicolons or extra whitespace
        sql = sql.strip().rstrip(';')
        
        # Fix column names with spaces and hyphens if needed - need to be more aggressive
        # No need to handle state_name as it doesn't have hyphens anymore
            
        if "patient - telemanas_id__age" in sql and "`patient - telemanas_id__age`" not in sql:
            import re
            sql = re.sub(r'(?<!`)patient - telemanas_id__age(?!`)', '`patient - telemanas_id__age`', sql)
            
        # Also handle WHERE clauses specifically which is where the error is occurring
        if "WHERE patient - telemanas_id__age" in sql:
            sql = sql.replace("WHERE patient - telemanas_id__age", "WHERE `patient - telemanas_id__age`")
        if "where patient - telemanas_id__age" in sql:
            sql = sql.replace("where patient - telemanas_id__age", "where `patient - telemanas_id__age`")
        
        # If using COUNT(*), replace with COUNT(telemanasid) for more accurate counting
        if "COUNT(*)" in sql:
            sql = sql.replace("COUNT(*)", "COUNT(telemanasid)")
        
        # Display the cleaned SQL
        st.write(sql)

        if sql.startswith("-- ERROR"):
            st.error(sql)
            chat.add_bot_message(sql)
        else:
            try:
                rows, columns = db_handler.execute_query(sql)
                if rows:
                    df = pd.DataFrame(rows, columns=columns)
                    st.dataframe(df)

                    img_path = Path("pie_chart.png")
                    if img_path.exists():
                        st.image(
                            str(img_path),
                            caption="Gender Distribution Pie Chart",
                            width=400
                        )

                        with open(img_path, "rb") as f:
                            img_bytes = f.read()
                        st.download_button(
                            label="Download chart as PNG",
                            data=img_bytes,
                            file_name="pie_chart.png",
                            mime="image/png"
                        )
                    else:
                        st.info("No chart available for this query.")

                    chat.add_bot_message("Here's the result of your query.")
                    
                else:
                    st.success("Query executed successfully. No rows returned.")
                    chat.add_bot_message("Query executed successfully. No rows returned.")
            except Exception as e:
                err_msg = f"Execution error: {e}"
                st.error(err_msg)
                chat.add_bot_message(err_msg)
                


if __name__ == "__main__":
    main()
