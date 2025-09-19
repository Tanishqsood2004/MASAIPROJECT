from ultralytics import YOLO

model = YOLO('runs/detect/train5/weights/best.pt')   # Use your best trained weights
results = model.val(data='data.yaml')
