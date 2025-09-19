import pandas as pd
import os

df = pd.read_csv('faces.csv')
os.makedirs('labels', exist_ok=True)

# For each image, create corresponding .txt file in YOLO format
for img_name, group in df.groupby('image_name'):
    img_width = group.iloc[0]['width']
    img_height = group.iloc[0]['height']
    label_path = os.path.join('labels', img_name.replace('.jpg', '.txt'))
    with open(label_path, 'w') as f:
        for _, row in group.iterrows():
            class_id = 0  # One class: face
            x0, y0, x1, y1 = row['x0'], row['y0'], row['x1'], row['y1']
            # YOLO format: <class> <x_center/width> <y_center/height> <box_width/width> <box_height/height>
            xc = (x0 + x1) / 2 / img_width
            yc = (y0 + y1) / 2 / img_height
            w = (x1 - x0) / img_width
            h = (y1 - y0) / img_height
            f.write(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
print("YOLO label conversion complete! All txt files are in your labels/ folder.")
