from ultralytics import YOLO

# Resume training from the last checkpoint
model = YOLO('runs/detect/train5/weights/last.pt')

results = model.train(
    data='data.yaml',
    epochs=50,      # Total epochs you want (not just the remainder)
    resume=True     # Ensures resuming from last.pt
)
