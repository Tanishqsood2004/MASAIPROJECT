from ultralytics import YOLO

model = YOLO('yolov8n.pt')
results = model.train(data='data.yaml', epochs=3, imgsz=320, batch=8, device='cpu')
