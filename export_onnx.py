from ultralytics import YOLO

model_path = "runs/pose/runs/apriltag_train/apriltag_yolov8n_pose/weights/best.pt"
print("加载训练好的模型...")
model = YOLO(model_path)

print("\n导出为 ONNX 格式 (CPU推理可提速2-3倍)...")
model.export(
    format="onnx",
    imgsz=640,
    dynamic=True,
    simplify=True,
    opset=12
)

print("\n✅ ONNX 模型已导出！")
print(f"位置: {model_path.replace('.pt', '.onnx')}")
print("\n使用方法:")
print("  from ultralytics import YOLO")
print(f"  model = YOLO('{model_path.replace('.pt', '.onnx')}')")
print("  results = model('image.jpg')")
