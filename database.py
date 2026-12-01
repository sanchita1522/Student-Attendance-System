import sqlite3
from pathlib import Path

class Database:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        self.initialize()

    def connect(self):
        con = sqlite3.connect(self.db_path)
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def initialize(self):
        with self.connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                department TEXT,
                semester TEXT,
                email TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                attendance_date TEXT NOT NULL,
                attendance_time TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Present',
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE,
                UNIQUE(student_id, attendance_date)
            );
            """)

    def add_student(self, d):
        with self.connect() as con:
            cur = con.execute("""INSERT INTO students(roll_no,name,department,semester,email)
                VALUES(?,?,?,?,?)""", (d["roll"],d["name"],d["department"],d["semester"],d["email"]))
            return cur.lastrowid

    def delete_student(self, sid):
        with self.connect() as con: con.execute("DELETE FROM students WHERE id=?", (sid,))

    def get_student(self, student_id):
        with self.connect() as con:
            return con.execute("SELECT id,roll_no,name,department,semester,email FROM students WHERE id=?", (student_id,)).fetchone()

    def get_students(self):
        with self.connect() as con:
            return con.execute("SELECT id,roll_no,name,department,semester,email FROM students ORDER BY name").fetchall()

    def count_students(self):
        with self.connect() as con: return con.execute("SELECT COUNT(*) FROM students").fetchone()[0]

    def count_present_today(self):
        from datetime import date
        with self.connect() as con:
            return con.execute("SELECT COUNT(*) FROM attendance WHERE attendance_date=? AND status='Present'",
                               (date.today().isoformat(),)).fetchone()[0]

    def count_attendance(self):
        with self.connect() as con: return con.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]

    def mark_attendance(self, sid, day, time):
        with self.connect() as con:
            con.execute("""INSERT OR IGNORE INTO attendance(student_id,attendance_date,attendance_time,status)
                           VALUES(?,?,?,'Present')""", (sid,day,time))

    def get_attendance(self):
        with self.connect() as con:
            return con.execute("""SELECT a.id,s.roll_no,s.name,a.attendance_date,a.attendance_time,a.status
                FROM attendance a JOIN students s ON s.id=a.student_id
                ORDER BY a.attendance_date DESC,a.attendance_time DESC""").fetchall()
