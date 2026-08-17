from ultralytics import YOLO
import time

model_path = "runs/pose/runs/apriltag_train/apriltag_yolov8n_pose/weights/best.pt"
test_image = "origin_data/test/test.jpg"

print("=" * 60)
print("YOLOv8 推理速度优化测试")
print("=" * 60)

print("\n【方案1】原始配置 (imgsz=640)")
model = YOLO(model_path)
start = time.time()
results = model(test_image, verbose=False)
elapsed = (time.time() - start) * 1000
print(f"推理时间: {elapsed:.1f}ms")
print(f"检测结果: {len(results[0].boxes)} 个 AprilTag")

print("\n【方案2】降低输入尺寸 (imgsz=320)")
model = YOLO(model_path)
start = time.time()
results = model(test_image, imgsz=320, verbose=False)
elapsed = (time.time() - start) * 1000
print(f"推理时间: {elapsed:.1f}ms (预期提速 3-4倍)")
print(f"检测结果: {len(results[0].boxes)} 个 AprilTag")

print("\n【方案3】更小输入尺寸 (imgsz=256)")
model = YOLO(model_path)
start = time.time()
results = model(test_image, imgsz=256, verbose=False)
elapsed = (time.time() - start) * 1000
print(f"推理时间: {elapsed:.1f}ms (预期提速 5-6倍)")
print(f"检测结果: {len(results[0].boxes)} 个 AprilTag")

print("\n【方案4】降低置信度阈值 + 小尺寸 (imgsz=320, conf=0.25)")
model = YOLO(model_path)
start = time.time()
results = model(test_image, imgsz=320, conf=0.25, verbose=False)
elapsed = (time.time() - start) * 1000
print(f"推理时间: {elapsed:.1f}ms")
print(f"检测结果: {len(results[0].boxes)} 个 AprilTag")

print("\n" + "=" * 60)
print("推荐配置:")
print("- 实时应用 (>30fps): imgsz=256, conf=0.25")
print("- 平衡模式 (15-20fps): imgsz=320, conf=0.3")
print("- 高精度模式 (<10fps): imgsz=640, conf=0.4")
print("=" * 60)
