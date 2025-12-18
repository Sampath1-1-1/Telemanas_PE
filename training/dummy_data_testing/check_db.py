import sqlite3

# Check the dummy database structure
conn = sqlite3.connect('check_sqls.db')
cur = conn.cursor()

print('🗄️ Database Schema:')
print('=' * 40)

# Get table names
cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = cur.fetchall()

for table in tables:
    table_name = table[0]
    print(f'📋 Table: {table_name}')
    
    # Get column info  
    cur.execute(f'PRAGMA table_info({table_name})')
    columns = cur.fetchall()
    
    for col in columns:
        col_name = col[1]
        col_type = col[2]
        print(f'  - {col_name} ({col_type})')
    
    # Get row count
    cur.execute(f'SELECT COUNT(*) FROM {table_name}')
    count = cur.fetchone()[0]
    print(f'  📊 Rows: {count}')
    print()

conn.close()