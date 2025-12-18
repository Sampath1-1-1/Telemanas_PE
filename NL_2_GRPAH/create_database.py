import sqlite3
from pathlib import Path

# Create database in the correct location
db_path = Path(__file__).parent / "database.sqlite"
conn = sqlite3.connect(str(db_path))
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS table1 (
    call_id TEXT,
    user_id TEXT,
    campaign_id INTEGER,
    phone_no TEXT,
    queue_language TEXT,
    preferred_language TEXT,
    created_time TEXT,
    triage TEXT,
    telemanasid TEXT PRIMARY KEY,
    call_types TEXT,
    incomplete_closure INTEGER,
    segment_id TEXT,
    reference_id TEXT,
    call_unsuccess_reason TEXT,
    prank_type TEXT,
    prank_id INTEGER,
    incomplete_closure_desc TEXT,
    call_source TEXT,
    call_start_time TEXT,
    call_end_time TEXT,
    call_duration FLOAT,
    callstarttime TEXT,
    callendtime TEXT,
    customertalktime TEXT,
    callstatus TEXT,
    transferredto TEXT,
    dispositioncode TEXT,
    video_initiated_segment_id TEXT,
    vdo_converted_status TEXT,
    vdo_resolution INTEGER,
    `patient - telemanas_id__creation_call_id` TEXT,
    `patient - telemanas_id__created_date` TEXT,
    `patient - telemanas_id__year_of_birth` INTEGER,
    `patient - telemanas_id__age` INTEGER,
    `patient - telemanas_id__restrict` INTEGER,
    `patient - telemanas_id__region` TEXT,
    `patient - telemanas_id__updated_by` TEXT,
    `patient - telemanas_id__city` TEXT,
    district_name TEXT,
    `config_state - state_name` TEXT,
    individual_calling TEXT,
    gender TEXT,
    `user_id__tmcname` TEXT,
    `user_id__statename` TEXT,
    `user_id__user_role` TEXT,
    incomplete_closure__name TEXT,
    callback_type__name TEXT
);
""")

conn.commit()
conn.close()
print(f"✅ Database created successfully at: {db_path}")
