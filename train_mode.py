from ultralytics import YOLO

# 步骤1：加载预训练的 YOLOv8n-pose（nano 姿态估计，含 4 角点关键点）
# 可选模型大小对比（从轻到重）：
# yolov8n-pose.pt → nano（最快、最小）
# yolov8s-pose.pt → small
# yolov8m-pose.pt → medium
# yolov8l-pose.pt → large
model = YOLO("yolov8n-pose.pt")

# 步骤2：开始训练
results = model.train(
    data="april_dataset/data.yaml",     # 需包含 kpt_shape / flip_idx 的 pose yaml
    epochs=50,                          # 建议 30-100，根据数据集大小调整
    imgsz=640,                          # 输入图像大小（AprilTag 常用 640）
    batch=4,                            # 根据显存调整（GPU 8GB 可 16-32，CPU 建议 4-8）
    name="apriltag_yolov8n_pose",       # 训练结果保存到 runs/pose/.../apriltag_yolov8n_pose/
    device='cpu',                       # 0=第一块 GPU，'cpu'=CPU，None=自动
    patience=20,                        # 早停：20 epoch 没提升就停止
    optimizer="auto",                   # 默认 auto（AdamW 等）
    lr0=0.01,                           # 初始学习率
    workers=4,                          # 数据加载线程数
    project="runs/apriltag_train",      # 自定义保存目录（可选）
    exist_ok=True                       # 覆盖同名实验
)

# 训练完成后，打印最佳模型路径
print("训练完成！最佳模型保存在：", results.save_dir + "/weights/best.pt")
#model.export(format="onnx", imgsz=640, dynamic=True)     # ONNX 格式
#model.export(format="openvino")                          # Intel 设备最快
#model.export(format="tflite")                            # 手机/边缘端
