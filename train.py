from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="logo_dataset/data.yaml",
    epochs=20,
    imgsz=640
)
