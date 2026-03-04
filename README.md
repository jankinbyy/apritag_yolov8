# AprilTag YOLOv8 检测项目

基于YOLOv8的AprilTag检测系统，支持RGB和灰度图输入，提供完整的数据生成、训练、测试和部署流程。

## 📋 目录

- [项目简介](#项目简介)
- [功能特性](#功能特性)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [使用指南](#使用指南)
- [性能优化](#性能优化)
- [部署方案](#部署方案)
- [常见问题](#常见问题)

---

## 🎯 项目简介

本项目使用YOLOv8模型进行AprilTag检测，相比传统的AprilTag检测库，具有更快的推理速度和更好的实时性能。项目包含完整的数据生成、模型训练、测试验证和多平台部署方案。

**主要优势：**
- ✅ 自动化数据集生成（基于dt-apriltags）
- ✅ 支持RGB和灰度图训练
- ✅ 多种模型导出格式（ONNX、OpenVINO等）
- ✅ 完整的性能优化方案
- ✅ 支持地平线X5等边缘设备部署

---

## ✨ 功能特性

### 数据处理
- 自动检测AprilTag并生成YOLO格式标注
- 支持批量处理原始图片
- 自动划分训练集和验证集

### 模型训练
- RGB三通道模型训练
- 灰度单通道模型训练（模型更小、速度更快）
- 支持CPU和GPU训练

### 模型导出
- PyTorch (.pt)
- ONNX (.onnx)
- 支持动态输入尺寸
- 模型简化和优化

### 性能优化
- 多种输入分辨率支持（256/320/640）
- OpenVINO优化（Intel CPU）
- TensorRT优化（NVIDIA GPU）
- INT8量化支持

---

## 🔧 环境要求

### 基础环境
```bash
Python >= 3.8
OpenCV >= 4.5
```

### Python依赖
```bash
pip install ultralytics>=8.0.0
pip install opencv-python
pip install numpy
pip install dt-apriltags
pip install pyyaml
```

### 可选依赖
```bash
# GPU支持
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# ONNX支持
pip install onnx onnxruntime

# OpenVINO支持（Intel CPU优化）
pip install openvino
```

---

## 🚀 快速开始

### 1. 克隆项目并安装依赖

```bash
git clone <repository-url>
cd traintag
git submodule update --init --recursive
pip install -r requirements.txt  # 如果有的话
```

### 2. 准备数据集

将原始图片放入 `origin_data/` 目录，然后运行：

```bash
# 自动检测AprilTag并生成标注
python data_generate.py

# 划分训练集和验证集
python split_dataset.py
```

### 3. 训练模型

**RGB模型训练：**
```bash
python train_mode.py
```

**灰度图模型训练（推荐）：**
```bash
python train_mode_grayscale.py
```

### 4. 测试模型

```bash
# 测试灰度图模型
python test_grayscale.py

# 测试ONNX模型
python test_onnx.py

# 性能测试
python test_optimized.py
```

---

## 📁 项目结构

```
traintag/
├── origin_data/              # 原始图片目录
│   └── *.jpg                 # 待处理的图片
├── april_dataset/            # 生成的数据集
│   ├── images/               # 标注后的图片
│   ├── labels/               # YOLO格式标注文件
│   ├── train/                # 训练集
│   │   ├── images/
│   │   └── labels/
│   ├── val/                  # 验证集
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml             # 数据集配置文件
├── runs/                     # 训练结果
│   └── apriltag_train/
│       ├── apriltag_yolov8n/           # RGB模型
│       │   └── weights/
│       │       ├── best.pt             # 最佳模型
│       │       └── best.onnx           # ONNX模型
│       └── apriltag_yolov8n_grayscale/ # 灰度图模型
│           └── weights/
│               ├── best.pt
│               ├── best.onnx
│               └── best_1ch.onnx
├── lib-dt-apriltags/         # AprilTag检测库（子模块）
├── x5/                       # 地平线X5部署相关
│   ├── convert_config.yaml   # 模型转换配置
│   ├── run.py                # X5推理脚本
│   └── 地平线X5部署指南.md
├── data_generate.py          # 数据集生成脚本
├── split_dataset.py          # 数据集划分脚本
├── train_mode.py             # RGB模型训练
├── train_mode_grayscale.py   # 灰度图模型训练
├── test.py                   # 基础测试脚本
├── test_grayscale.py         # 灰度图模型测试
├── test_onnx.py              # ONNX模型测试
├── test_optimized.py         # 性能优化测试
├── validate_model.py         # 模型验证
├── 速度优化方案.md            # 性能优化文档
└── README.md                 # 本文件
```

---

## 📖 使用指南

### 数据集生成

#### 方法1：批量处理（推荐）

```bash
# 1. 将原始图片放入 origin_data/ 目录
# 2. 运行数据生成脚本
python data_generate.py

# 3. 划分训练集和验证集
python split_dataset.py
```

#### 方法2：实时采集

```python
from data_generate import detect_and_annotate_apriltag

# 使用摄像头实时采集
detect_and_annotate_apriltag(use_camera=True)
# 按 's' 保存当前帧，按 'q' 退出
```

### 模型训练

#### RGB模型（标准三通道）

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model.train(
    data="april_dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    device='cpu',  # 或 0 使用GPU
    name="apriltag_yolov8n"
)
```

#### 灰度图模型（单通道，更快）

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model.train(
    data="april_dataset/data_grayscale.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    device='cpu',
    name="apriltag_yolov8n_grayscale"
)
```

**灰度图模型优势：**
- 模型更小（约减少33%）
- 推理速度略快
- 适合边缘设备部署

### 模型推理

#### 基础推理

```python
from ultralytics import YOLO

model = YOLO("runs/apriltag_train/apriltag_yolov8n/weights/best.pt")
results = model("test_image.jpg", imgsz=640)

# 显示结果
results[0].show()

# 获取检测框
boxes = results[0].boxes
for box in boxes:
    print(f"置信度: {box.conf}, 坐标: {box.xyxy}")
```

#### 灰度图推理

```python
from ultralytics import YOLO
import cv2

model = YOLO("runs/apriltag_train/apriltag_yolov8n_grayscale/weights/best.pt")

# 方法1：直接使用（自动转换）
results = model("test_image.jpg", imgsz=320)

# 方法2：手动转换为灰度图
img = cv2.imread("test_image.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
results = model(gray, imgsz=320)
```

#### ONNX推理

```python
from ultralytics import YOLO

# 加载ONNX模型
model = YOLO("runs/apriltag_train/apriltag_yolov8n_grayscale/weights/best.onnx")

# 推理（灰度图需转为3通道）
import cv2
img = cv2.imread("test_image.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

results = model(gray_3ch, imgsz=320)
```

### 模型导出

```python
from ultralytics import YOLO

model = YOLO("runs/apriltag_train/apriltag_yolov8n/weights/best.pt")

# 导出ONNX
model.export(format="onnx", imgsz=640, dynamic=True, simplify=True)

# 导出OpenVINO（Intel CPU优化）
model.export(format="openvino")

# 导出TensorRT（NVIDIA GPU优化）
model.export(format="engine", device=0)

# 导出TFLite（移动端）
model.export(format="tflite")
```

---

## ⚡ 性能优化

### 当前性能基准

| 平台 | 输入尺寸 | 推理时间 | FPS |
|------|---------|---------|-----|
| Intel i7 CPU | 640x640 | 162-223ms | 4-6 |
| Intel i7 CPU | 320x320 | 39-112ms | 9-25 |
| 地平线X5 BPU | 320x320 | 5-8ms | 125-200 |

### 优化方案

#### 1. 降低输入尺寸（立即可用，提速2-2.2x）

```python
# 推荐使用320x320
results = model("image.jpg", imgsz=320)

# 极致速度使用256x256
results = model("image.jpg", imgsz=256)
```

**效果：**
- 640→320: 提速2倍
- 640→256: 提速2.2倍
- AprilTag检测精度几乎不受影响

#### 2. 使用GPU（提速10-50x）

```python
# 训练时
model.train(device=0)

# 推理时
results = model("image.jpg", device=0)
```

**要求：**
- NVIDIA GPU（GTX 1050及以上）
- CUDA 11.0+
- 至少2GB显存

#### 3. OpenVINO优化（Intel CPU，提速2-3x）

```python
# 导出OpenVINO格式
model.export(format="openvino")

# 使用
model = YOLO("best_openvino_model/")
results = model("image.jpg", imgsz=320)
```

#### 4. INT8量化（提速1.5-2x）

```python
# 导出量化模型
model.export(format="onnx", int8=True, data="april_dataset/data.yaml")
```

**详细优化方案请参考：** [`速度优化方案.md`](速度优化方案.md)

---

## 🚢 部署方案

### 1. 本地部署（Python）

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model("image.jpg", imgsz=320)
```

### 2. ONNX Runtime部署

```python
import onnxruntime as ort

session = ort.InferenceSession("best.onnx")
# 进行推理...
```

### 3. 地平线X5部署

地平线X5使用BPU加速，性能提升5-8倍，功耗降低5倍。

**部署流程：**
1. 导出ONNX模型（已完成）
2. 安装地平线工具链
3. 准备校准数据集
4. 转换为地平线.bin格式
5. 在X5板子上运行

**详细部署指南：** [`x5/地平线X5部署指南.md`](x5/地平线X5部署指南.md)

**预期性能：**
- 推理时间：5-8ms（320x320）
- FPS：125-200
- 功耗：2-3W

### 4. 移动端部署

```python
# 导出TFLite
model.export(format="tflite")
```

---

## ❓ 常见问题

### Q1: 训练时显存不足怎么办？

**解决方案：**
```python
# 减小batch size
model.train(batch=2)  # 或 batch=1

# 减小输入尺寸
model.train(imgsz=320)

# 使用CPU训练
model.train(device='cpu')
```

### Q2: 检测精度不够怎么办？

**优化建议：**
1. 增加训练数据量（建议500+张）
2. 增加训练轮数（epochs=100）
3. 使用更大的模型（yolov8s.pt或yolov8m.pt）
4. 调整置信度阈值（conf=0.15）
5. 使用更高的输入分辨率（imgsz=640）

### Q3: 推理速度太慢怎么办？

**优化方案（按优先级）：**
1. 降低输入尺寸（imgsz=320或256）
2. 使用GPU推理（device=0）
3. 导出ONNX或OpenVINO格式
4. 使用灰度图模型
5. 部署到边缘设备（如地平线X5）

详见：[`速度优化方案.md`](速度优化方案.md)

### Q4: 如何处理不同光照条件？

**建议：**
1. 训练数据包含多种光照条件
2. 使用灰度图模型（对光照变化更鲁棒）
3. 数据增强（YOLOv8自动支持）
4. 调整图像预处理参数

### Q5: 灰度图模型和RGB模型哪个好？

**对比：**

| 特性 | RGB模型 | 灰度图模型 |
|------|---------|-----------|
| 模型大小 | 6MB | ~4MB |
| 推理速度 | 基准 | 略快5-10% |
| 精度 | 高 | 相近 |
| 适用场景 | 通用 | 边缘设备、实时应用 |

**推荐：** 边缘设备和实时应用使用灰度图模型

---

## 📊 训练结果

训练完成后，结果保存在 `runs/apriltag_train/` 目录：

```
runs/apriltag_train/apriltag_yolov8n/
├── weights/
│   ├── best.pt          # 最佳模型
│   ├── last.pt          # 最后一轮模型
│   └── best.onnx        # ONNX模型
├── results.png          # 训练曲线
├── confusion_matrix.png # 混淆矩阵
├── val_batch0_pred.jpg  # 验证集预测示例
└── args.yaml            # 训练参数
```

**关键指标：**
- **mAP50**: 平均精度（IoU=0.5）
- **Precision**: 精确率
- **Recall**: 召回率
- **F1-Score**: F1分数

---

## 🤝 贡献

欢迎提交Issue和Pull Request！

---

## 📄 许可证

本项目使用的主要依赖：
- YOLOv8: AGPL-3.0
- dt-apriltags: MIT
- OpenCV: Apache 2.0

---

## 📧 联系方式

如有问题或建议，请提交Issue或联系项目维护者。

---

## 🙏 致谢

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [dt-apriltags](https://github.com/duckietown/lib-dt-apriltags)
- [AprilTag](https://april.eecs.umich.edu/software/apriltag.html)

---

**最后更新：** 2026-03-04
