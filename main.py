import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path
import cv2
import sqlite3
import csv
from datetime import datetime, date
import numpy as np

from database import Database
from face_engine import FaceEngine

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
FACES_DIR = DATA_DIR / "faces"
MODEL_DIR = DATA_DIR / "model"
for folder in (DATA_DIR, FACES_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)

class SmartAttendApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SmartAttend AI | Student Attendance")
        self.root.geometry("1100x700")
        self.root.minsize(900, 600)
        self.db = Database(DATA_DIR / "attendance.db")
        self.engine = FaceEngine(FACES_DIR, MODEL_DIR)
        self.style = ttk.Style()
        try: self.style.theme_use("clam")
        except tk.TclError: pass
        self.style.configure("Treeview", rowheight=27, font=("Segoe UI", 10))
        self.style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        self.build_ui()
        self.refresh_dashboard()
        self.refresh_students()
        self.refresh_attendance()

    def build_ui(self):
        header = tk.Frame(self.root, bg="#172554", height=72)
        header.pack(fill="x")
        tk.Label(header, text="SMARTATTEND AI", bg="#172554", fg="white",
                 font=("Segoe UI", 20, "bold")).pack(side="left", padx=24, pady=16)
        tk.Label(header, text="Face Recognition Attendance System", bg="#172554",
                 fg="#bfdbfe", font=("Segoe UI", 10)).pack(side="left", pady=22)
        body = tk.Frame(self.root, bg="#f1f5f9")
        body.pack(fill="both", expand=True)
        nav = tk.Frame(body, bg="#1e293b", width=205)
        nav.pack(side="left", fill="y")
        nav.pack_propagate(False)
        self.content = tk.Frame(body, bg="#f1f5f9")
        self.content.pack(side="left", fill="both", expand=True, padx=22, pady=20)
        for label, callback in [
            ("Dashboard", self.show_dashboard),
            ("Register Student", self.show_register),
            ("Train Face Model", self.train_model),
            ("Mark Attendance", self.show_attendance_camera),
            ("Students", self.show_students),
            ("Attendance Records", self.show_records),
            ("Export CSV Report", self.export_report),
        ]:
            tk.Button(nav, text=label, command=callback, anchor="w", padx=18,
                      bg="#1e293b", fg="white", activebackground="#334155",
                      activeforeground="white", relief="flat", font=("Segoe UI", 11),
                      cursor="hand2").pack(fill="x", ipady=13, padx=7, pady=3)
        tk.Label(nav, text="LOCAL DEMO VERSION", bg="#1e293b", fg="#94a3b8",
                 font=("Segoe UI", 8, "bold")).pack(side="bottom", pady=18)

    def clear(self):
        for w in self.content.winfo_children(): w.destroy()

    def page_title(self, title, subtitle=""):
        tk.Label(self.content, text=title, bg="#f1f5f9", fg="#0f172a",
                 font=("Segoe UI", 22, "bold")).pack(anchor="w")
        if subtitle:
            tk.Label(self.content, text=subtitle, bg="#f1f5f9", fg="#64748b",
                     font=("Segoe UI", 10)).pack(anchor="w", pady=(3, 16))

    def card(self, parent, title, value, color):
        f = tk.Frame(parent, bg="white", highlightbackground="#e2e8f0", highlightthickness=1)
        f.pack(side="left", fill="both", expand=True, padx=(0, 12), pady=8)
        tk.Label(f, text=title, bg="white", fg="#64748b", font=("Segoe UI", 10)).pack(anchor="w", padx=18, pady=(16, 5))
        tk.Label(f, text=str(value), bg="white", fg=color, font=("Segoe UI", 25, "bold")).pack(anchor="w", padx=18, pady=(0, 16))

    def show_dashboard(self):
        self.clear(); self.page_title("Dashboard", "Overview of your attendance system")
        total = self.db.count_students()
        today = self.db.count_present_today()
        records = self.db.count_attendance()
        row = tk.Frame(self.content, bg="#f1f5f9"); row.pack(fill="x")
        self.card(row, "Registered students", total, "#2563eb")
        self.card(row, "Present today", today, "#059669")
        self.card(row, "Total attendance entries", records, "#7c3aed")
        box = tk.Frame(self.content, bg="white", padx=22, pady=20)
        box.pack(fill="x", pady=18)
        tk.Label(box, text="Getting started", bg="white", fg="#0f172a",
                 font=("Segoe UI", 15, "bold")).pack(anchor="w")
        steps = ["1. Register each student and capture face samples.",
                 "2. Train the face recognition model.",
                 "3. Open Mark Attendance and start the webcam.",
                 "4. Export attendance records when required."]
        for s in steps:
            tk.Label(box, text=s, bg="white", fg="#334155", font=("Segoe UI", 11)).pack(anchor="w", pady=7)
        tk.Label(self.content, text="Tip: use consistent lighting and capture multiple face angles.",
                 bg="#f1f5f9", fg="#64748b", font=("Segoe UI", 10)).pack(anchor="w")

    def refresh_dashboard(self):
        # Dashboard is rebuilt when selected.
        pass

    def show_register(self):
        self.clear(); self.page_title("Register Student", "Enter student details, then capture face samples")
        form = tk.Frame(self.content, bg="white", padx=24, pady=22)
        form.pack(anchor="nw", fill="x")
        fields = [("Roll number", "roll"), ("Full name", "name"), ("Department", "department"),
                  ("Semester", "semester"), ("Email (optional)", "email")]
        self.reg_vars = {}
        for label, key in fields:
            line = tk.Frame(form, bg="white"); line.pack(fill="x", pady=7)
            tk.Label(line, text=label, width=19, anchor="w", bg="white", fg="#334155",
                     font=("Segoe UI", 10)).pack(side="left")
            var = tk.StringVar(); self.reg_vars[key] = var
            tk.Entry(line, textvariable=var, font=("Segoe UI", 10), relief="solid", bd=1).pack(side="left", fill="x", expand=True, ipady=6)
        tk.Button(form, text="Save student & capture face", command=self.register_and_capture,
                  bg="#2563eb", fg="white", relief="flat", padx=16, pady=10,
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(18, 0))
        tk.Label(self.content, text="Capture guidance: face the camera, remove obstructions, and slowly turn slightly left/right.",
                 bg="#f1f5f9", fg="#64748b", wraplength=760).pack(anchor="w", pady=12)

    def register_and_capture(self):
        d = {k:v.get().strip() for k,v in self.reg_vars.items()}
        if not d["roll"] or not d["name"]:
            messagebox.showerror("Missing details", "Roll number and full name are required."); return
        try:
            sid = self.db.add_student(d)
        except sqlite3.IntegrityError:
            messagebox.showerror("Duplicate roll number", "This roll number is already registered."); return
        count = self.engine.capture_samples(sid, FACES_DIR / str(sid), self.root)
        if count == 0:
            self.db.delete_student(sid)
            messagebox.showwarning("No samples captured", "Student was not saved because no face samples were captured.")
        else:
            messagebox.showinfo("Registration complete", f"Saved {count} face samples for {d['name']}. Train the model next.")
        self.refresh_students()

    def train_model(self):
        try:
            count = self.engine.train()
            messagebox.showinfo("Training complete", f"Model trained using {count} face images.")
        except Exception as e:
            messagebox.showerror("Training failed", str(e))

    def show_attendance_camera(self):
        self.clear(); self.page_title("Mark Attendance", "Start the camera; press Q in the camera window to stop")
        info = tk.Frame(self.content, bg="white", padx=22, pady=20); info.pack(fill="x")
        tk.Label(info, text="Attendance session", bg="white", fg="#0f172a",
                 font=("Segoe UI", 14, "bold")).pack(anchor="w")
        tk.Label(info, text="Recognized students are marked present once per day. Keep the camera steady and ensure good lighting.",
                 bg="white", fg="#475569", wraplength=750).pack(anchor="w", pady=8)
        tk.Button(info, text="Start webcam attendance", command=self.run_attendance,
                  bg="#059669", fg="white", relief="flat", padx=18, pady=11,
                  font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=8)
        tk.Label(self.content, text="Note: recognition is a convenience tool, not proof of identity. A teacher should supervise the session.",
                 bg="#f1f5f9", fg="#b45309", wraplength=760).pack(anchor="w", pady=12)

    def run_attendance(self):
        if not self.engine.model_ready():
            messagebox.showwarning("Model not trained", "Register students and train the model first."); return
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Camera error", "Could not open webcam. Check camera permissions."); return
        marked = set()
        face_cascade = self.engine.cascade
        recognizer = self.engine.recognizer
        while True:
            ok, frame = cap.read()
            if not ok: break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(90,90))
            for (x,y,w,h) in faces:
                roi = cv2.resize(gray[y:y+h, x:x+w], (200,200))
                label, confidence = recognizer.predict(roi)
                # LBPH confidence is a distance: lower is better.
                if confidence < self.engine.threshold and label in self.engine.labels:
                    sid = int(label)
                    student = self.db.get_student(sid)
                    if student is None:
                        color = (0,165,255); text = "Unknown"
                        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                        cv2.putText(frame, text, (x, max(25,y-10)), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
                        continue
                    name = student[2]
                    color = (40,180,80)
                    if sid not in marked:
                        self.db.mark_attendance(sid, date.today().isoformat(), datetime.now().strftime("%H:%M:%S"))
                        marked.add(sid)
                    text = f"{name} | Present"
                else:
                    color = (0,165,255); text = "Unknown"
                cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                cv2.putText(frame, text, (x, max(25,y-10)), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
            cv2.putText(frame, "Q: quit | SmartAttend AI", (12,28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 2)
            cv2.imshow("SmartAttend AI - Attendance", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
        cap.release(); cv2.destroyAllWindows()
        self.refresh_attendance()
        messagebox.showinfo("Session ended", f"New attendance marks this session: {len(marked)}")

    def show_students(self):
        self.clear(); self.page_title("Students", "Registered student directory")
        self.student_tree = self.make_tree(["ID","Roll No.","Name","Department","Semester","Email"])
        self.refresh_students()

    def make_tree(self, cols):
        wrap = tk.Frame(self.content, bg="white"); wrap.pack(fill="both", expand=True, pady=8)
        tree = ttk.Treeview(wrap, columns=cols, show="headings")
        for c in cols:
            tree.heading(c, text=c); tree.column(c, width=130, anchor="w")
        tree.pack(fill="both", expand=True)
        return tree

    def refresh_students(self):
        if hasattr(self, "student_tree") and self.student_tree.winfo_exists():
            for i in self.student_tree.get_children(): self.student_tree.delete(i)
            for row in self.db.get_students(): self.student_tree.insert("", "end", values=row)

    def show_records(self):
        self.clear(); self.page_title("Attendance Records", "All attendance entries stored in the local database")
        self.record_tree = self.make_tree(["ID","Roll No.","Name","Date","Time","Status"])
        self.refresh_attendance()

    def refresh_attendance(self):
        if hasattr(self, "record_tree") and self.record_tree.winfo_exists():
            for i in self.record_tree.get_children(): self.record_tree.delete(i)
            for row in self.db.get_attendance(): self.record_tree.insert("", "end", values=row)

    def export_report(self):
        rows = self.db.get_attendance()
        if not rows:
            messagebox.showinfo("No records", "There are no attendance records to export."); return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                    filetypes=[("CSV files","*.csv")], initialfile="attendance_report.csv")
        if not path: return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Attendance ID","Roll Number","Student Name","Date","Time","Status"])
            writer.writerows(rows)
        messagebox.showinfo("Export complete", f"Report saved to:\n{path}")

if __name__ == "__main__":
    root = tk.Tk()
    app = SmartAttendApp(root)
    root.mainloop()
