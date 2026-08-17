import os
import shutil
import random

from data_generate import build_data_yaml_content

DATASET_DIR = "april_dataset"
TRAIN_RATIO = 0.8

images_dir = os.path.join(DATASET_DIR, "images")
labels_dir = os.path.join(DATASET_DIR, "labels")

train_images_dir = os.path.join(DATASET_DIR, "train", "images")
train_labels_dir = os.path.join(DATASET_DIR, "train", "labels")
val_images_dir = os.path.join(DATASET_DIR, "val", "images")
val_labels_dir = os.path.join(DATASET_DIR, "val", "labels")

os.makedirs(train_images_dir, exist_ok=True)
os.makedirs(train_labels_dir, exist_ok=True)
os.makedirs(val_images_dir, exist_ok=True)
os.makedirs(val_labels_dir, exist_ok=True)

image_files = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
random.seed(42)
random.shuffle(image_files)

split_idx = int(len(image_files) * TRAIN_RATIO)
train_files = image_files[:split_idx]
val_files = image_files[split_idx:]

print(f"总图片数: {len(image_files)}")
print(f"训练集: {len(train_files)} 张")
print(f"验证集: {len(val_files)} 张")

for img_file in train_files:
    base_name = os.path.splitext(img_file)[0]
    shutil.copy(os.path.join(images_dir, img_file), 
                os.path.join(train_images_dir, img_file))
    label_file = f"{base_name}.txt"
    if os.path.exists(os.path.join(labels_dir, label_file)):
        shutil.copy(os.path.join(labels_dir, label_file), 
                    os.path.join(train_labels_dir, label_file))

for img_file in val_files:
    base_name = os.path.splitext(img_file)[0]
    shutil.copy(os.path.join(images_dir, img_file), 
                os.path.join(val_images_dir, img_file))
    label_file = f"{base_name}.txt"
    if os.path.exists(os.path.join(labels_dir, label_file)):
        shutil.copy(os.path.join(labels_dir, label_file), 
                    os.path.join(val_labels_dir, label_file))

print("\n数据集划分完成！")
print(f"训练集: {train_images_dir}")
print(f"验证集: {val_images_dir}")

abs_dataset_path = os.path.abspath(DATASET_DIR)
yaml_content = build_data_yaml_content(
    abs_dataset_path,
    train="train/images",
    val="val/images",
)

yaml_path = os.path.join(DATASET_DIR, "data.yaml")
with open(yaml_path, 'w', encoding='utf-8') as f:
    f.write(yaml_content)

print(f"\ndata.yaml 已更新: {yaml_path}")
print("标注格式: YOLOv8-pose (bbox + 4 角点)")
