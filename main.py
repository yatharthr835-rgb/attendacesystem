import json
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import cv2
from PIL import Image, ImageTk
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
STUDENTS_DIR = DATA_DIR / "students"
MODEL_DIR = ROOT / "models"
STUDENTS_FILE = DATA_DIR / "students.json"
MODEL_FILE = MODEL_DIR / "lbph_model.yml"
LABELS_FILE = MODEL_DIR / "labels.json"

for folder in (DATA_DIR, STUDENTS_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)
if not STUDENTS_FILE.exists():
    STUDENTS_FILE.write_text(json.dumps({"students": []}, indent=2), encoding="utf-8")

# OpenCV's built-in frontal-face detector.
CASCADE_FILE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(CASCADE_FILE)

class FaceRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("College Face Recognition - Starter")
        self.root.geometry("1100x720")
        self.root.minsize(900, 620)
        self.root.configure(bg="#eef3f9")

        self.cap = None
        self.running = False
        self.mode = "idle"  # idle, enroll, recognize
        self.enroll_id = ""
        self.enroll_name = ""
        self.saved_count = 0
        self.frame_count = 0
        self.recognizer = None
        self.label_to_student = {}
        self.last_result = "Camera stopped"

        self._build_ui()
        self._load_model()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#123b70", height=70)
        header.pack(fill="x")
        tk.Label(header, text="COLLEGE FACE RECOGNITION",
                 font=("Segoe UI", 20, "bold"), fg="white", bg="#123b70").pack(side="left", padx=24, pady=16)
        tk.Label(header, text="Prototype 1.0  |  Local JSON + student image folders",
                 font=("Segoe UI", 10), fg="#d9e8ff", bg="#123b70").pack(side="right", padx=24)

        body = tk.Frame(self.root, bg="#eef3f9")
        body.pack(fill="both", expand=True, padx=18, pady=18)

        left = tk.Frame(body, bg="white", highlightbackground="#d7e1ee", highlightthickness=1)
        left.pack(side="left", fill="y", padx=(0, 16))
        left.configure(width=290)
        left.pack_propagate(False)

        tk.Label(left, text="Student Enrollment", font=("Segoe UI", 15, "bold"),
                 bg="white", fg="#17365d").pack(anchor="w", padx=18, pady=(20, 12))
        tk.Label(left, text="Student ID", bg="white", fg="#34445a",
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=18)
        self.id_entry = ttk.Entry(left, font=("Segoe UI", 11))
        self.id_entry.pack(fill="x", padx=18, pady=(5, 12))
        tk.Label(left, text="Student Name", bg="white", fg="#34445a",
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=18)
        self.name_entry = ttk.Entry(left, font=("Segoe UI", 11))
        self.name_entry.pack(fill="x", padx=18, pady=(5, 14))

        self.enroll_btn = tk.Button(left, text="Capture / Register Face", command=self.start_enrollment,
                                    bg="#1769c2", fg="white", activebackground="#0e559f",
                                    relief="flat", font=("Segoe UI", 10, "bold"), pady=11, cursor="hand2")
        self.enroll_btn.pack(fill="x", padx=18, pady=5)
        self.rec_btn = tk.Button(left, text="Start Recognition", command=self.start_recognition,
                                 bg="#16834a", fg="white", activebackground="#106b3b",
                                 relief="flat", font=("Segoe UI", 10, "bold"), pady=11, cursor="hand2")
        self.rec_btn.pack(fill="x", padx=18, pady=5)
        self.stop_btn = tk.Button(left, text="Stop Camera", command=self.stop_camera,
                                  bg="#e9eef5", fg="#26384d", relief="flat",
                                  font=("Segoe UI", 10, "bold"), pady=10, cursor="hand2")
        self.stop_btn.pack(fill="x", padx=18, pady=5)

        tk.Label(left, text="How this prototype works", font=("Segoe UI", 12, "bold"),
                 bg="white", fg="#17365d").pack(anchor="w", padx=18, pady=(25, 8))
        tips = ("1. Enter a unique Student ID and name.\n"
                "2. Capture 30 face samples in good lighting.\n"
                "3. Register another student if needed.\n"
                "4. Click Start Recognition to test matching.\n\n"
                "Keep the face centered and remove obstructions.")
        tk.Label(left, text=tips, justify="left", wraplength=245,
                 bg="white", fg="#53657a", font=("Segoe UI", 9), line spacing=5).pack(anchor="w", padx=18)

        right = tk.Frame(body, bg="white", highlightbackground="#d7e1ee", highlightthickness=1)
        right.pack(side="left", fill="both", expand=True)
        tk.Label(right, text="Live Camera", font=("Segoe UI", 15, "bold"),
                 bg="white", fg="#17365d").pack(anchor="w", padx=18, pady=(16, 8))
        self.video_label = tk.Label(right, bg="#172638", text="Camera is stopped",
                                    fg="white", font=("Segoe UI", 16))
        self.video_label.pack(fill="both", expand=True, padx=18, pady=(0, 12))
        self.status_var = tk.StringVar(value="Ready. Start enrollment or recognition.")
        tk.Label(right, textvariable=self.status_var, bg="#eaf2fb", fg="#17365d",
                 anchor="w", font=("Segoe UI", 10, "bold"), padx=12, pady=10).pack(fill="x", padx=18, pady=(0, 16))

    def _read_students(self):
        try:
            return json.loads(STUDENTS_FILE.read_text(encoding="utf-8")).get("students", [])
        except (json.JSONDecodeError, OSError):
            return []

    def _write_students(self, students):
        temp = STUDENTS_FILE.with_suffix(".tmp")
        temp.write_text(json.dumps({"students": students}, indent=2), encoding="utf-8")
        temp.replace(STUDENTS_FILE)

    def _open_camera(self):
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera error", "Could not open webcam. Check camera permission and connection.")
            self.cap = None
            return False
        self.running = True
        self._update_frame()
        return True

    def start_enrollment(self):
        student_id = self.id_entry.get().strip()
        name = self.name_entry.get().strip()
        if not student_id or not name:
            messagebox.showwarning("Missing details", "Enter both Student ID and Student Name.")
            return
        if any(ch in student_id for ch in r'\/:*?"<>|') or student_id in (".", ".."):
            messagebox.showwarning("Invalid ID", "Use a simple Student ID such as STU001.")
            return
        students = self._read_students()
        existing = next((s for s in students if s["student_id"].lower() == student_id.lower()), None)
        if existing:
            if not messagebox.askyesno("Student exists", "This ID already exists. Add new face samples to this student?"):
                return
        self.enroll_id, self.enroll_name = student_id, name
        self.saved_count = 0
        self.frame_count = 0
        self.mode = "enroll"
        if self._open_camera():
            self.status_var.set("Enrollment active: collecting 30 face samples. Look at the camera and turn slightly.")

    def start_recognition(self):
        self._load_model()
        if self.recognizer is None:
            messagebox.showinfo("No trained model", "Register at least one student first, then start recognition.")
            return
        self.mode = "recognize"
        if self._open_camera():
            self.status_var.set("Recognition active. Look toward the webcam.")

    def stop_camera(self):
        self.running = False
        self.mode = "idle"
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_label.configure(image="", text="Camera is stopped")
        self.video_label.image = None
        self.status_var.set("Camera stopped.")

    def _update_frame(self):
        if not self.running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok:
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(90, 90))
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

            if len(faces):
                x, y, w, h = faces[0]
                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, (200, 200))
                label_text = "Face detected"

                if self.mode == "enroll":
                    self.frame_count += 1
                    if self.frame_count % 4 == 0 and self.saved_count < 30:
                        student_folder = STUDENTS_DIR / self.enroll_id
                        student_folder.mkdir(parents=True, exist_ok=True)
                        image_path = student_folder / f"face_{self.saved_count+1:02d}.jpg"
                        cv2.imwrite(str(image_path), face)
                        self.saved_count += 1
                        self.status_var.set(f"Collecting face samples: {self.saved_count}/30")
                    label_text = f"Capturing {self.saved_count}/30"
                    if self.saved_count >= 30:
                        self._finish_enrollment()
                        label_text = "Enrollment complete"

                elif self.mode == "recognize" and self.recognizer is not None:
                    predicted, confidence = self.recognizer.predict(face)
                    student = self.label_to_student.get(str(predicted))
                    # LBPH confidence is a distance; lower is a closer match.
                    if student and confidence < 75:
                        label_text = f"{student['name']} ({student['student_id']})"
                        self.status_var.set(f"Recognized: {student['name']} | Match distance: {confidence:.1f}")
                    else:
                        label_text = "Unknown face"
                        self.status_var.set("No confident match. Try better lighting or register more samples.")

                cv2.rectangle(frame, (x, y), (x+w, y+h), (40, 210, 90), 2)
                cv2.putText(frame, label_text, (x, max(25, y-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 210, 90), 2)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            image.thumbnail((760, 500))
            photo = ImageTk.PhotoImage(image=image)
            self.video_label.configure(image=photo, text="")
            self.video_label.image = photo

        self.root.after(20, self._update_frame)

    def _finish_enrollment(self):
        self.mode = "idle"
        students = self._read_students()
        existing = next((s for s in students if s["student_id"].lower() == self.enroll_id.lower()), None)
        if existing:
            existing["name"] = self.enroll_name
            existing["face_registered"] = True
            existing["image_folder"] = f"data/students/{self.enroll_id}"
        else:
            students.append({
                "student_id": self.enroll_id,
                "name": self.enroll_name,
                "face_registered": True,
                "image_folder": f"data/students/{self.enroll_id}"
            })
        self._write_students(students)
        self._train_model()
        self.status_var.set(f"Saved 30 face samples for {self.enroll_name}. Model trained.")
        messagebox.showinfo("Enrollment complete", f"30 face samples saved for {self.enroll_name} ({self.enroll_id}).")

    def _train_model(self):
        if not hasattr(cv2, "face"):
            messagebox.showerror("OpenCV module missing", "Install opencv-contrib-python. See README.")
            return
        images, labels = [], []
        students = self._read_students()
        self.label_to_student = {}
        for label, student in enumerate(students, start=1):
            folder = STUDENTS_DIR / student["student_id"]
            if not folder.exists():
                continue
            self.label_to_student[str(label)] = student
            for path in sorted(folder.glob("face_*.jpg")):
                img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    images.append(cv2.resize(img, (200, 200)))
                    labels.append(label)
        if not images:
            self.recognizer = None
            return
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.train(images, np.array(labels, dtype=np.int32))
        self.recognizer.write(str(MODEL_FILE))
        LABELS_FILE.write_text(json.dumps(self.label_to_student, indent=2), encoding="utf-8")

    def _load_model(self):
        if not hasattr(cv2, "face") or not MODEL_FILE.exists() or not LABELS_FILE.exists():
            self.recognizer = None
            return
        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(str(MODEL_FILE))
            self.label_to_student = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
        except Exception:
            self.recognizer = None

    def close(self):
        self.stop_camera()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    root.mainloop()
