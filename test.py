from ultralytics import YOLO

# 加载训练好的模型
model = YOLO("runs/detect/runs/apriltag_train/apriltag_yolov8n/weights/best.pt")   # 或 last.pt

# 单张图片预测
results = model("origin_data/test/test.jpg")               # 或文件夹、视频、摄像头 0
results[0].show()                               # 显示结果