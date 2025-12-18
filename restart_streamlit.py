"""
Quick restart script to clear any stuck Streamlit processes
"""
import os
import sys
import subprocess

def restart_streamlit():
    print("🔄 Restarting Streamlit...")
    
    # Kill any existing streamlit processes
    try:
        if os.name == 'nt':  # Windows
            subprocess.run(['taskkill', '/F', '/IM', 'streamlit.exe'], 
                         capture_output=True, text=True)
            subprocess.run(['taskkill', '/F', '/IM', 'python.exe'], 
                         capture_output=True, text=True)
        else:  # Unix/Linux
            subprocess.run(['pkill', '-f', 'streamlit'], 
                         capture_output=True, text=True)
    except:
        pass
    
    print("✅ Cleared any stuck processes")
    print("🚀 Now run: streamlit run run.py")

if __name__ == "__main__":
    restart_streamlit()