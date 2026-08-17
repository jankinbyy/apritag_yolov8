from ultralytics import YOLO
import cv2
import numpy as np

# 灰度图模型路径
model_path = "runs/pose/runs/apriltag_train/apriltag_yolov8n_pose_grayscale/weights/best.pt"
test_image = "origin_data/test/test.jpg"

print("=== 灰度图模型测试 ===\n")

# 加载灰度图训练的模型
model = YOLO(model_path)

# 方法1：直接使用（YOLOv8会自动转换为灰度图）
print("【方法1】直接使用彩色图片路径（自动转换）")
results = model(test_image, imgsz=320, verbose=True)
print(f"检测结果: {len(results[0].boxes)} 个 AprilTag\n")

# 方法2：手动转换为灰度图后推理
print("【方法2】手动转换为灰度图")
img = cv2.imread(test_image)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 保存临时灰度图
temp_gray_path = "temp_gray.jpg"
cv2.imwrite(temp_gray_path, gray)

results = model(temp_gray_path, imgsz=320, verbose=True)
print(f"检测结果: {len(results[0].boxes)} 个 AprilTag\n")

# 显示结果
results[0].show()

# 清理临时文件
import os
if os.path.exists(temp_gray_path):
    os.remove(temp_gray_path)

print("\n💡 提示:")
print("  - 灰度图模型接受单通道输入")
print("  - 可以直接使用彩色图片，YOLOv8会自动转换")
print("  - 模型大小更小，推理速度可能略快")
# 测试ONNX模型
print("\n" + "=" * 60)
print("【ONNX模型测试 - 3通道灰度图输入】")
print("=" * 60)

# 加载ONNX模型
onnx_model = YOLO("runs/pose/runs/apriltag_train/apriltag_yolov8n_pose_grayscale/weights/best.onnx")

print("\n方法1：灰度图转3通道（推荐）")
img = cv2.imread("origin_data/test/test.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 将单通道灰度图转换为3通道（复制到RGB三个通道）
gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
print(f"  原始灰度图形状: {gray.shape}")
print(f"  转换后3通道形状: {gray_3ch.shape}")

# 使用320分辨率推理
results = onnx_model(gray_3ch, imgsz=320, verbose=True)
print(f"  检测结果: {len(results[0].boxes)} 个 AprilTag")
results[0].show()

print("\n方法2：使用numpy stack转3通道")
gray_3ch_stack = np.stack([gray, gray, gray], axis=-1)  # (H,W) -> (H,W,3)
print(f"  Stack后形状: {gray_3ch_stack.shape}")
results = onnx_model(gray_3ch_stack, imgsz=320, verbose=True)
print(f"  检测结果: {len(results[0].boxes)} 个 AprilTag")

print("\n✅ ONNX模型使用3通道灰度图推理成功！")
