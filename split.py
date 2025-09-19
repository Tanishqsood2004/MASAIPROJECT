import os, shutil, random

images_list = [f for f in os.listdir('images') if f.endswith('.jpg')]
random.shuffle(images_list)
n = len(images_list)
train_split, val_split = int(0.7 * n), int(0.9 * n)

splits = {
    'train': images_list[:train_split],
    'val': images_list[train_split:val_split],
    'test': images_list[val_split:]
}

for split in ['train', 'val', 'test']:
    os.makedirs(f'images/{split}', exist_ok=True)
    os.makedirs(f'labels/{split}', exist_ok=True)
    for img in splits[split]:
        # Move images
        shutil.move(f'images/{img}', f'images/{split}/{img}')
        # Move corresponding labels
        label_file = img.replace('.jpg', '.txt')
        shutil.move(f'labels/{label_file}', f'labels/{split}/{label_file}')
print("Dataset split complete! Check images/train, images/val, images/test etc.")
