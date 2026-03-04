from ultralytics import YOLO
import yaml

# 步骤1：修改 data.yaml 以支持灰度图（单通道）
data_yaml_path = "april_dataset/data_grayscale.yaml"

# 读取原始配置
with open("april_dataset/data.yaml", 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

# 添加灰度图配置
data_config['ch'] = 1  # 设置为单通道（灰度图）

# 保存新配置
with open(data_yaml_path, 'w', encoding='utf-8') as f:
    yaml.dump(data_config, f, allow_unicode=True, default_flow_style=False)

print(f"✅ 已创建灰度图配置文件: {data_yaml_path}")
print(f"   通道数: {data_config['ch']}")

# 步骤2：加载预训练模型并修改输入通道
model = YOLO("yolov8n.pt")

# 步骤3：开始训练（YOLOv8会自动调整第一层卷积以适应单通道输入）
print("\n开始灰度图训练...")
results = model.train(
    data=data_yaml_path,                # 使用灰度图配置
    epochs=50,
    imgsz=640,
    batch=4,
    name="apriltag_yolov8n_grayscale",  # 区分灰度图模型
    device='cpu',
    patience=20,
    optimizer="auto",
    lr0=0.01,
    workers=4,
    project="runs/apriltag_train",
    exist_ok=True
)

print("\n训练完成！最佳模型保存在：", results.save_dir + "/weights/best.pt")
print("该模型接受灰度图输入（单通道）")

# 导出ONNX格式
print("\n导出ONNX格式...")
model = YOLO(results.save_dir + "/weights/best.pt")
model.export(format="onnx", imgsz=640, dynamic=True, simplify=True)
print("✅ ONNX模型已导出")
