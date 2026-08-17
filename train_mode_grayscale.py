from ultralytics import YOLO
import yaml

# 步骤1：基于 pose 版 data.yaml 生成灰度图配置
data_yaml_path = "april_dataset/data_grayscale.yaml"

with open("april_dataset/data.yaml", 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

data_config['ch'] = 1  # 单通道灰度图
if 'kpt_shape' not in data_config:
    data_config['kpt_shape'] = [4, 3]
if 'flip_idx' not in data_config:
    data_config['flip_idx'] = [1, 0, 3, 2]

with open(data_yaml_path, 'w', encoding='utf-8') as f:
    yaml.dump(data_config, f, allow_unicode=True, default_flow_style=False)

print(f"✅ 已创建灰度图 pose 配置文件: {data_yaml_path}")
print(f"   通道数: {data_config['ch']}")
print(f"   kpt_shape: {data_config['kpt_shape']}")

# 步骤2：加载预训练 YOLOv8n-pose
model = YOLO("yolov8n-pose.pt")

# 步骤3：开始训练
print("\n开始灰度图 YOLO-pose 训练...")
results = model.train(
    data=data_yaml_path,
    epochs=50,
    imgsz=640,
    batch=4,
    name="apriltag_yolov8n_pose_grayscale",
    device='cpu',
    patience=20,
    optimizer="auto",
    lr0=0.01,
    workers=4,
    project="runs/apriltag_train",
    exist_ok=True
)

print("\n训练完成！最佳模型保存在：", results.save_dir + "/weights/best.pt")
print("该模型接受灰度图输入（单通道），输出 AprilTag 框 + 4 角点")

# 导出ONNX格式
print("\n导出ONNX格式...")
model = YOLO(results.save_dir + "/weights/best.pt")
model.export(format="onnx", imgsz=640, dynamic=True, simplify=True)
print("✅ ONNX模型已导出")
