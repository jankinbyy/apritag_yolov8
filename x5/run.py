from hobot_dnn import pyeasy_dnn as dnn
import cv2

# 加载BPU模型
models = dnn.load('./apriltag_yolov8n.bin')

# 读取并预处理图片
img = cv2.imread('test.jpg')
img_resized = cv2.resize(img, (320, 320))

# BPU推理
outputs = models[0].forward(img_resized)

# 后处理得到检测框
# outputs格式: (1, 5, 8400) - [x, y, w, h, conf]