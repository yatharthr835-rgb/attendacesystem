# College Face Recognition Starter (Windows)

This is the first prototype only: face detection, student face enrollment, and local face matching.
It is not yet the complete college attendance system.

## Requirements
- Windows 10 or Windows 11
- Python 3.10 or 3.11 (64-bit recommended)
- A working webcam

## Setup
1. Extract this ZIP.
2. Open the extracted `College_Face_Recognition_Starter` folder.
3. In File Explorer, click the address bar, type `cmd`, and press Enter.
4. Run:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

If `py -3.11` is not available, use `py -m venv .venv` instead.

## Test
1. Enter a unique ID such as `STU001` and the student's name.
2. Click **Capture / Register Face**.
3. Look at the webcam; slowly turn slightly left/right. The app collects 30 samples.
4. Register another student using a different ID.
5. Click **Start Recognition** to test whether the webcam can match a registered student.
6. Click **Stop Camera** when finished.

## Storage
- `data/students.json`: student IDs and names.
- `data/students/STU001/face_01.jpg` etc.: face samples saved under the student's ID.
- `models/lbph_model.yml`: locally trained LBPH model.
- `models/labels.json`: model label-to-student mapping.

## Important limitations
- This is a learning prototype, not production-grade identity verification.
- A face detector only locates a face; LBPH performs basic appearance-based matching and can be fooled by photos or video replay.
- Do not use this prototype alone to make official attendance decisions.
- Before college deployment, add liveness/anti-spoofing, consent and retention rules, secure access, audit logs, server-side validation, and testing under different lighting/camera conditions.
- The sample threshold (`75`) is only a starting point. Calibrate it with real consented test samples and measure false matches and missed matches.
- Keep the data folder private and restrict Windows account access. Face images are sensitive biometric data.
