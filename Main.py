import cv2
import pandas as pd
from ultralytics import YOLO
import yt_dlp
import os

# CONFIG
INPUT_VIDEO = r"C:\Users\Shirly\OneDrive\Desktop\python\Yolo Logo Detection\yolo_env\Sample_video.mp4"
OUTPUT_VIDEO = "output_detected.mp4"
CSV_FILE = "detections.csv"
MODEL_PATH = r"runs/detect/train2/weights/best.pt"

# STEP 1: DOWNLOAD VIDEO
if not os.path.exists(INPUT_VIDEO):
    raise FileNotFoundError("❌ Input video not found")

print("✅ Using local video")

# STEP 2: LOAD MODEL
model = YOLO(MODEL_PATH)
print("✅ Model loaded")

# STEP 3: VIDEO SETUP
cap = cv2.VideoCapture(INPUT_VIDEO)

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

if not out.isOpened():
    raise RuntimeError("VideoWriter failed")

# STEP 4: DETECTION + CSV
detections = []
frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.25, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            # Only Adidas & Puma
            if label not in ["adidas", "puma"]:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            # Draw box
            color = (0, 255, 0) if label == "adidas" else (255, 0, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            detections.append([
                frame_id, label, conf, x1, y1, x2, y2
            ])

    out.write(frame)
    frame_id += 1


# STEP 5: SAVE CSV
df = pd.DataFrame(
    detections,
    columns=["frame", "brand", "confidence", "x1", "y1", "x2", "y2"]
)
df.to_csv(CSV_FILE, index=False)

cap.release()
out.release()

print("DONE!")
print("Output Video:", OUTPUT_VIDEO)
print("CSV File:", CSV_FILE)