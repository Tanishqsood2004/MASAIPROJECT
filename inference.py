from ultralytics import YOLO

# Load your trained model
model = YOLO('runs/detect/train5/weights/best.pt')

# Path to your random photo
photo_path = '/Users/tanishqsood/Desktop/MASAIPROJECT/my4.jpeg'  # Update path as needed

# Run detection
results = model.predict(
    source=photo_path,
    save=True,            # Saves result image with bounding boxes
    conf=0.25             # Confidence threshold (optional)
)

print("Detection complete. Results saved in 'runs/detect/predict/'")
