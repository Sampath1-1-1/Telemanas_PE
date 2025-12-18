import sqlite3, json
from tqdm import tqdm  # Optional for progress bar
import os

# Connect to dummy DB
conn = sqlite3.connect("check_sqls.db")
cur = conn.cursor()

# Path to dataset (use relative path)
dataset_path = "lora_sql_sqlite_v7_train.json"

# Check if file exists
if not os.path.exists(dataset_path):
    print(f"❌ Dataset file not found: {dataset_path}")
    exit(1)

valid, invalid = 0, []
print("🔍 Validating SQL queries...")

# Load JSON array (not JSONL)
print("📂 Loading dataset...")
with open(dataset_path, "r", encoding="utf8") as f:
    dataset = json.load(f)

print(f"📊 Loaded {len(dataset)} examples")

# Validate each SQL query
for i, ex in enumerate(tqdm(dataset, desc="Validating")):
    sql_query = ex["output"]
    try:
        cur.execute(sql_query)
        valid += 1
    except Exception as e:
        invalid.append({
            "index": i,
            "error": str(e),
            "query": sql_query,
            "instruction": ex.get("instruction", "")[:100] + "..."
        })

print(f"\n✅ Valid queries: {valid}")
print(f"❌ Invalid queries: {len(invalid)}")

if invalid:
    print(f"\n🔍 Sample errors:")
    for error in invalid[:5]:  # Show first 5 errors
        print(f"  Index {error['index']}: {error['error']}")

# Save invalid ones
if invalid:
    with open("invalid_queries.json", "w", encoding="utf8") as f:
        json.dump(invalid, f, indent=2, ensure_ascii=False)
    print(f"\n📄 Invalid queries saved to invalid_queries.json")
else:
    print(f"\n🎉 All {valid} queries are valid!")

# Close connection
conn.close()

print("\n📊 Validation Summary:")
print(f"  Total queries: {len(dataset)}")
print(f"  Valid: {valid} ({valid/len(dataset)*100:.1f}%)")
print(f"  Invalid: {len(invalid)} ({len(invalid)/len(dataset)*100:.1f}%)")
