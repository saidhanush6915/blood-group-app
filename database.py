import sqlite3
import os

DB_PATH = 'blood_project.db'

def get_connection():
    return sqlite3.connect(DB_PATH)

def init_db():
    conn = get_connection()
    c = conn.cursor()
    # Create patients table
    c.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER,
            gender TEXT
        )
    ''')
    # Create predictions table
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            file_path TEXT,
            mode TEXT,
            blood_group TEXT,
            confidence REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(patient_id) REFERENCES patients(id)
        )
    ''')
    conn.commit()
    conn.close()

def add_patient(p_id, p_name, p_age, p_gender):
    try:
        conn = get_connection()
        c = conn.cursor()
        c.execute('INSERT INTO patients (id, name, age, gender) VALUES (?, ?, ?, ?)', 
                  (p_id, p_name, p_age, p_gender))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        # Patient ID already exists
        return False
    except Exception as e:
        print(f"Error adding patient: {e}")
        return False

def get_all_patients():
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT rowid, id, name, age, gender FROM patients ORDER BY name')
    patients = c.fetchall()
    conn.close()
    return patients

def add_prediction(patient_id, file_path, mode, bg, conf):
    try:
        conn = get_connection()
        c = conn.cursor()
        c.execute('''
            INSERT INTO predictions (patient_id, file_path, mode, blood_group, confidence) 
            VALUES (?, ?, ?, ?, ?)
        ''', (patient_id, file_path, mode, bg, conf))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error adding prediction: {e}")
        return False

def get_patient_history(p_id):
    conn = get_connection()
    c = conn.cursor()
    # Returns rows from predictions for the given patient ID
    # History tuple in app.py uses:
    # record[2] -> file_path
    # record[3] -> mode
    # record[4] -> result (blood_group)
    # record[5] -> confidence
    # record[6] -> timestamp
    c.execute('''
        SELECT id, patient_id, file_path, mode, blood_group, confidence, timestamp 
        FROM predictions 
        WHERE patient_id = ? 
        ORDER BY timestamp DESC
    ''', (p_id,))
    history = c.fetchall()
    conn.close()
    return history
