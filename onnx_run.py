from ultralytics import YOLO

# 加载ONNX模型
model = YOLO("runs/pose/runs/apriltag_train/apriltag_yolov8n_pose/weights/best.onnx")

# 使用320分辨率推理
results = model("origin_data/test/test.jpg", imgsz=320)
results[0].show()                               # 显示结果
# 推理时间: ~39ms (25 FPS)