from ultralytics import YOLO
import cv2
import face_recognition

# Load the YOLOv8 trained face detection model
model = YOLO('runs/detect/train5/weights/best.pt')

# Path to input image
image_path = 'test1img.jpg'
image = cv2.imread(image_path)

# Run YOLOv8 face detection
results = model.predict(source=image_path, conf=0.25)

# Extract bounding boxes from YOLO results (x1, y1, x2, y2 format)
boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)

# Process each detected face
for (x1, y1, x2, y2) in boxes:
    # Crop detected face from image
    face_img = image[y1:y2, x1:x2]

    # Convert face image from BGR to RGB (face_recognition expects RGB)
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)

    # Detect facial landmarks using face_recognition
    face_landmarks = face_recognition.face_landmarks(face_rgb)

    # Draw landmarks on face_img
    for landmarks in face_landmarks:
        for feature, points in landmarks.items():
            for point in points:
                cv2.circle(face_img, point, 2, (0, 255, 0), -1)

    # Replace the face region with annotated face
    image[y1:y2, x1:x2] = face_img

# Show or save the output image with bounding boxes and landmarks
cv2.imshow('Face with Landmarks', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
# To save image:
# cv2.imwrite('output_with_landmarks.jpg', image)
