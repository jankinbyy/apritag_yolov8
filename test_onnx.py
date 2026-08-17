from ultralytics import YOLO
import time
import os

pt_model_path = "runs/pose/runs/apriltag_train/apriltag_yolov8n_pose/weights/best.pt"
onnx_model_path = pt_model_path.replace('.pt', '.onnx')
test_image = "origin_data/test/test.jpg"

if not os.path.exists(onnx_model_path):
    print("❌ ONNX模型不存在，请先运行 export_onnx.py")
    exit(1)

print("=" * 60)
print("PyTorch (.pt) vs ONNX 速度对比")
print("=" * 60)

# 测试 640 分辨率
print("\n【测试1: imgsz=640 (默认)】")
print("-" * 60)

print("\n  PyTorch 模型 (640):")
model_pt = YOLO(pt_model_path)
times_pt_640 = []
for i in range(5):
    start = time.time()
    results = model_pt(test_image, imgsz=640, verbose=False)
    elapsed = (time.time() - start) * 1000
    times_pt_640.append(elapsed)
    if i == 0:
        print(f"    首次推理: {elapsed:.1f}ms (包含模型加载)")
avg_pt_640 = sum(times_pt_640[1:]) / len(times_pt_640[1:])
print(f"    平均推理: {avg_pt_640:.1f}ms")

print("\n  ONNX 模型 (640):")
model_onnx = YOLO(onnx_model_path)
times_onnx_640 = []
for i in range(5):
    start = time.time()
    results = model_onnx(test_image, imgsz=640, verbose=False)
    elapsed = (time.time() - start) * 1000
    times_onnx_640.append(elapsed)
    if i == 0:
        print(f"    首次推理: {elapsed:.1f}ms (包含模型加载)")
avg_onnx_640 = sum(times_onnx_640[1:]) / len(times_onnx_640[1:])
print(f"    平均推理: {avg_onnx_640:.1f}ms")

speedup_640 = avg_pt_640 / avg_onnx_640
print(f"\n  🚀 ONNX 提速: {speedup_640:.2f}x")
print(f"     FPS: {1000/avg_pt_640:.1f} → {1000/avg_onnx_640:.1f}")

# 测试 320 分辨率
print("\n" + "=" * 60)
print("【测试2: imgsz=320 (推荐)】")
print("-" * 60)

print("\n  PyTorch 模型 (320):")
times_pt_320 = []
for i in range(5):
    start = time.time()
    results = model_pt(test_image, imgsz=320, verbose=False)
    elapsed = (time.time() - start) * 1000
    times_pt_320.append(elapsed)
    if i == 0:
        print(f"    首次推理: {elapsed:.1f}ms")
avg_pt_320 = sum(times_pt_320[1:]) / len(times_pt_320[1:])
print(f"    平均推理: {avg_pt_320:.1f}ms")

print("\n  ONNX 模型 (320):")
times_onnx_320 = []
for i in range(5):
    start = time.time()
    results = model_onnx(test_image, imgsz=320, verbose=False)
    elapsed = (time.time() - start) * 1000
    times_onnx_320.append(elapsed)
    if i == 0:
        print(f"    首次推理: {elapsed:.1f}ms")
avg_onnx_320 = sum(times_onnx_320[1:]) / len(times_onnx_320[1:])
print(f"    平均推理: {avg_onnx_320:.1f}ms")

speedup_320 = avg_pt_320 / avg_onnx_320
print(f"\n  🚀 ONNX 提速: {speedup_320:.2f}x")
print(f"     FPS: {1000/avg_pt_320:.1f} → {1000/avg_onnx_320:.1f}")

# 总结对比
print("\n" + "=" * 60)
print("【综合对比总结】")
print("=" * 60)
print(f"\n{'配置':<20} {'PyTorch':<12} {'ONNX':<12} {'提速':<10} {'FPS'}")
print("-" * 60)
print(f"{'imgsz=640':<20} {avg_pt_640:>8.1f}ms   {avg_onnx_640:>8.1f}ms   {speedup_640:>5.2f}x    {1000/avg_onnx_640:>5.1f}")
print(f"{'imgsz=320':<20} {avg_pt_320:>8.1f}ms   {avg_onnx_320:>8.1f}ms   {speedup_320:>5.2f}x    {1000/avg_onnx_320:>5.1f}")

print("\n💡 最佳配置推荐:")
print(f"   ONNX + imgsz=320: {avg_onnx_320:.1f}ms ({1000/avg_onnx_320:.1f} FPS)")
print(f"   相比原始配置 (PyTorch 640): 提速 {avg_pt_640/avg_onnx_320:.2f}x")
print("=" * 60)
