from ultralytics import YOLO
import torch
import onnx
from onnx import helper, numpy_helper
import numpy as np

model_path = "runs/pose/runs/apriltag_train/apriltag_yolov8n_pose_grayscale/weights/best.pt"

print("=" * 60)
print("灰度图模型 ONNX 导出工具")
print("=" * 60)

# 方案1：标准导出（3通道输入）
print("\n【方案1】标准ONNX导出 (3通道输入)")
print("加载训练好的模型...")
model = YOLO(model_path)

print("导出为 ONNX 格式...")
onnx_path_3ch = model.export(
    format="onnx",
    imgsz=640,
    dynamic=True,
    simplify=True,
    opset=12
)

print(f"✅ 3通道ONNX模型已导出: {onnx_path_3ch}")
print("   输入形状: (batch, 3, height, width)")

# 方案2：尝试修改ONNX模型为单通道（实验性）
print("\n" + "=" * 60)
print("【方案2】修改为单通道ONNX (实验性)")
print("=" * 60)

try:
    # 加载ONNX模型
    onnx_model = onnx.load(onnx_path_3ch)
    
    # 获取第一个输入节点
    input_node = onnx_model.graph.input[0]
    print(f"\n原始输入形状: {[d.dim_value if d.dim_value > 0 else d.dim_param for d in input_node.type.tensor_type.shape.dim]}")
    
    # 修改输入通道数从3到1
    input_node.type.tensor_type.shape.dim[1].dim_value = 1
    
    print(f"修改后输入形状: {[d.dim_value if d.dim_value > 0 else d.dim_param for d in input_node.type.tensor_type.shape.dim]}")
    
    # 保存修改后的模型
    onnx_path_1ch = onnx_path_3ch.replace('.onnx', '_1ch.onnx')
    onnx.save(onnx_model, onnx_path_1ch)
    
    print(f"\n✅ 单通道ONNX模型已保存: {onnx_path_1ch}")
    print("   输入形状: (batch, 1, height, width)")
    print("\n⚠️  警告: 此模型可能无法正常工作，因为第一层卷积权重仍是3通道")
    print("   建议使用方案3重新训练并导出")
    
except Exception as e:
    print(f"❌ 修改失败: {e}")

# 方案3说明
print("\n" + "=" * 60)
print("【方案3】真正的单通道训练和导出（推荐）")
print("=" * 60)
print("""
要获得真正的单通道ONNX模型，需要：

1. 在 data.yaml 中设置 ch: 1
2. 使用灰度图数据集训练
3. 训练时YOLOv8会自动调整第一层卷积为1通道
4. 导出ONNX时会保持1通道输入

当前模型说明：
- 虽然用灰度图训练，但YOLOv8在读取时会自动转为3通道
- 这是因为预训练权重是3通道的
- 导出ONNX时也会保持3通道输入

解决方案：
- 使用3通道ONNX模型（推荐）
- 推理时将灰度图转为3通道：cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
- 或者保存灰度图为文件，YOLOv8会自动处理
""")

print("\n" + "=" * 60)
print("推荐使用方式")
print("=" * 60)
print("""
from ultralytics import YOLO
import cv2

# 加载3通道ONNX模型
model = YOLO('best.onnx')

# 方法1：直接使用图片路径（最简单）
results = model('gray_image.jpg', imgsz=320)

# 方法2：手动转换灰度图为3通道
img = cv2.imread('image.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)  # 转为3通道
cv2.imwrite('temp.jpg', gray_3ch)
results = model('temp.jpg', imgsz=320)

# 方法3：使用numpy数组（需要3通道）
gray_3ch = np.stack([gray, gray, gray], axis=-1)  # (H,W) -> (H,W,3)
results = model(gray_3ch, imgsz=320)
""")

print("=" * 60)
