from ultralytics import YOLO
import cv2
import os
from pathlib import Path

ORIGIN_DATA_DIR = "origin_data"
RESULTS_DIR = "validation_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

best_model_path = "runs/apriltag_train/apriltag_yolov8n/weights/best.pt"

if not os.path.exists(best_model_path):
    print(f"错误：模型文件不存在: {best_model_path}")
    print("请先完成训练")
    exit(1)

print(f"加载训练好的模型: {best_model_path}")
model = YOLO(best_model_path)

image_files = [f for f in os.listdir(ORIGIN_DATA_DIR) 
               if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

print(f"\n开始验证 {len(image_files)} 张原始图片...")

total_images = 0
detected_images = 0
total_detections = 0

for idx, img_file in enumerate(image_files, 1):
    img_path = os.path.join(ORIGIN_DATA_DIR, img_file)
    img = cv2.imread(img_path)
    
    if img is None:
        print(f"[{idx}/{len(image_files)}] 跳过：无法读取 {img_file}")
        continue
    
    results = model.predict(img, conf=0.25, iou=0.45, verbose=False)
    
    total_images += 1
    detections = len(results[0].boxes)
    
    if detections > 0:
        detected_images += 1
        total_detections += detections
        
        annotated_img = results[0].plot()
        save_path = os.path.join(RESULTS_DIR, f"pred_{img_file}")
        cv2.imwrite(save_path, annotated_img)
        
        print(f"[{idx}/{len(image_files)}] {img_file}: 检测到 {detections} 个 AprilTag")
    else:
        print(f"[{idx}/{len(image_files)}] {img_file}: 未检测到 AprilTag")

print(f"\n验证完成！")
print(f"总验证: {total_images} 张图片")
print(f"检测到标签: {detected_images} 张图片，共 {total_detections} 个 AprilTag")
print(f"检测率: {detected_images/total_images*100:.2f}%")
print(f"结果保存在: {RESULTS_DIR}/")

print("\n运行验证集评估...")
metrics = model.val(data="april_dataset/data.yaml", split='val')
print(f"\n验证集指标:")
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall: {metrics.box.mr:.4f}")
