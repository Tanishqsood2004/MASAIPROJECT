import os

def count_images(folder):
    return len([f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

train_folder = 'images/train'
val_folder = 'images/val'
test_folder = 'images/test'

train_count = count_images(train_folder)
val_count = count_images(val_folder)
test_count = count_images(test_folder)

total_images = train_count + val_count + test_count

print(f"Training images: {train_count}")
print(f"Validation images: {val_count}")
print(f"Test images: {test_count}")
print(f"Total images in dataset: {total_images}")
