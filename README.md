# SmartAttend AI — Student Attendance System

A local desktop application for student registration, webcam face capture, OpenCV LBPH face recognition, attendance logging, and CSV export.

## Requirements
- Windows 10/11 (also works on Linux/macOS with a working webcam and Tkinter)
- Python 3.10 or 3.11 recommended
- Webcam
- 4 GB RAM minimum; 8 GB recommended

## Setup (Windows)
1. Install Python 3.10/3.11 and tick **Add Python to PATH**.
2. Extract this folder.
3. Open Command Prompt in the project folder.
4. Create and activate a virtual environment:
   ```bat
   python -m venv .venv
   .venv\Scripts\activate
   ```
5. Install dependencies:
   ```bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Run:
   ```bat
   python main.py
   ```

## First run
1. Choose **Register Student**.
2. Enter a unique roll number and name.
3. Click **Save student & capture face**. Look at the webcam; press Q to cancel.
4. Repeat for each student.
5. Choose **Train Face Model**.
6. Choose **Mark Attendance** and start the webcam. Press Q in the camera window to stop.
7. View records or export a CSV report.

## Important implementation note
This starter uses LBPH (Local Binary Patterns Histograms), available through `opencv-contrib-python`. Lower LBPH confidence/distance means a closer match. The default threshold is 75; tune it using your own validation images. This is a classical computer-vision ML baseline, not a deep neural face-embedding model.

## Data locations
- `data/attendance.db`: SQLite database
- `data/faces/<student_id>/`: captured grayscale face samples
- `data/model/`: trained LBPH model and label metadata

Do not commit or publicly share the `data/` folder. Face images and derived models are biometric data. Obtain informed consent, restrict access, set a retention policy, and delete data when no longer needed.

## Troubleshooting
- `cv2.face` missing: uninstall conflicting OpenCV packages and install the contrib package:
  `pip uninstall opencv-python opencv-contrib-python -y`
  `pip install opencv-contrib-python==4.10.0.84`
- Camera does not open: close other apps using the webcam and check OS camera permissions.
- Recognition is inaccurate: recapture samples with even lighting, include slight left/right angles, avoid backlighting, and tune `threshold` in `face_engine.py`.
- Tkinter missing on Linux: install the OS package `python3-tk`.

## Current scope / limitations
- Attendance uniqueness is one student per calendar day. For multiple classes or subjects per day, extend the database unique key to include `subject_id`/`session_id`.
- The starter has no authentication layer; add admin/teacher login before any real institutional deployment.
- No liveness/anti-spoofing is implemented. A printed photo or phone display may fool basic face recognition. Supervise attendance and do not use this as the sole proof of presence.
- Use a teacher-reviewed process for corrections and disputed matches.
