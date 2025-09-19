from ultralytics import YOLO
import os
MODEL_PATH = 'runs/detect/train2/weights/best.pt'  
TEST_IMAGE_DIR = 'images/test/'
SAVE_DIR = 'runs/detect/predictions/'
def main():
    model = YOLO(MODEL_PATH)
    if not os.path.exists(TEST_IMAGE_DIR):
        print(f"Test image directory {TEST_IMAGE_DIR} not found!")
        return
    os.makedirs(SAVE_DIR, exist_ok=True)
    results = model.predict(
        source=TEST_IMAGE_DIR,
        save=True,
        conf=0.25,
        save_dir=SAVE_DIR
    )

    print(f"Detection completed on all test images in {TEST_IMAGE_DIR}")
    print(f"Predicted images with bounding boxes are saved in: {SAVE_DIR}")

if __name__ == '__main__':
    main()
