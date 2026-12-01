from pathlib import Path
import cv2
import numpy as np
import json

class FaceEngine:
    def __init__(self, faces_dir, model_dir):
        self.faces_dir = Path(faces_dir); self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "lbph_model.yml"
        self.labels_path = self.model_dir / "labels.json"
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.cascade.empty(): raise RuntimeError("Could not load OpenCV Haar cascade.")
        if not hasattr(cv2, "face"):
            raise RuntimeError("OpenCV face module missing. Install opencv-contrib-python, not opencv-python.")
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.labels = {}
        self.threshold = 75.0
        self.load_model()

    def capture_samples(self, student_id, folder, parent, target=30):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened(): raise RuntimeError("Cannot open webcam.")
        count = 0
        try:
            while count < target:
                ok, frame = cap.read()
                if not ok: break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.cascade.detectMultiScale(gray, 1.2, 5, minSize=(100,100))
                for (x,y,w,h) in faces[:1]:
                    face = cv2.resize(gray[y:y+h, x:x+w], (200,200))
                    cv2.imwrite(str(folder / f"{count:03d}.jpg"), face)
                    count += 1
                    cv2.rectangle(frame,(x,y),(x+w,y+h),(0,220,0),2)
                    cv2.putText(frame,f"Samples: {count}/{target}",(12,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,220,0),2)
                cv2.imshow("Capture face samples - Q to cancel", frame)
                key = cv2.waitKey(120) & 0xFF
                if key == ord("q"): break
        finally:
            cap.release(); cv2.destroyAllWindows()
        return count

    def train(self):
        images, ids, labels = [], [], {}
        for student_folder in self.faces_dir.iterdir():
            if not student_folder.is_dir(): continue
            try: sid = int(student_folder.name)
            except ValueError: continue
            for image_path in student_folder.glob("*.jpg"):
                img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                if img is None: continue
                img = cv2.resize(img, (200,200))
                images.append(img); ids.append(sid)
        if not images: raise ValueError("No face samples found. Register students first.")
        # Store student IDs as model labels; names are loaded from DB-independent metadata at capture time.
        self.recognizer.train(images, np.array(ids, dtype=np.int32))
        self.recognizer.write(str(self.model_path))
        # Keep ID -> ID mapping; current student names are resolved from SQLite in the app.
        labels = {str(sid): {"id": sid, "name": f"Student {sid}"} for sid in sorted(set(ids))}
        self.labels = {int(k): v for k,v in labels.items()}
        self.labels_path.write_text(json.dumps(labels, indent=2), encoding="utf-8")
        return len(images)

    def load_model(self):
        if self.model_path.exists() and self.labels_path.exists():
            self.recognizer.read(str(self.model_path))
            raw = json.loads(self.labels_path.read_text(encoding="utf-8"))
            self.labels = {int(k):v for k,v in raw.items()}

    def model_ready(self):
        return self.model_path.exists() and bool(self.labels)
