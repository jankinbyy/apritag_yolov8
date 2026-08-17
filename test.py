from ultralytics import YOLO
import cv2
import os
import numpy as np

OUT_DIR = "test_results"
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_CANDIDATES = [
    "runs/pose/runs/apriltag_train/apriltag_yolov8n_pose/weights/best.pt",
    "runs/apriltag_train/apriltag_yolov8n_pose/weights/best.pt",
    "runs/pose/apriltag_train/apriltag_yolov8n_pose/weights/best.pt",
    "runs/detect/runs/apriltag_train/apriltag_yolov8n/weights/best.pt",
]

TEST_IMAGES = [
    "origin_data/test/test.jpg",
]


def find_model():
    for path in MODEL_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def save_image(path, img):
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError(f"编码失败: {path}")
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def annotate(result):
    vis = result.plot()
    if result.keypoints is None or result.keypoints.xy is None:
        return vis

    kxy = result.keypoints.xy.cpu().numpy()
    kconf = None
    if result.keypoints.conf is not None:
        kconf = result.keypoints.conf.cpu().numpy()

    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for inst_i, pts in enumerate(kxy):
        for j, (x, y) in enumerate(pts):
            if x <= 0 and y <= 0:
                continue
            pt = (int(x), int(y))
            color = colors[j % len(colors)]
            cv2.circle(vis, pt, 5, color, -1)
            label = str(j)
            if kconf is not None:
                label = f"{j}:{kconf[inst_i, j]:.2f}"
            cv2.putText(vis, label, (pt[0] + 6, pt[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if len(pts) >= 4:
            poly = np.array([[int(x), int(y)] for x, y in pts[:4] if not (x <= 0 and y <= 0)],
                            dtype=np.int32)
            if len(poly) >= 3:
                cv2.polylines(vis, [poly], isClosed=True, color=(0, 255, 255), thickness=2)
    return vis


def main():
    model_path = find_model()
    if model_path is None:
        print("错误：未找到模型权重，已尝试：")
        for p in MODEL_CANDIDATES:
            print(f"  - {p}")
        print("请先运行 python train_mode.py 训练 YOLOv8n-pose")
        raise SystemExit(1)

    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    is_pose = model.task == "pose"
    print(f"任务类型: {model.task}")

    extra = [
        os.path.join("origin_data", f)
        for f in sorted(os.listdir("origin_data"))
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ][:3]
    images = [p for p in TEST_IMAGES if os.path.exists(p)] + extra
    if not images:
        print("错误：没有找到测试图片")
        raise SystemExit(1)

    saved = []
    for img_path in images:
        print(f"\n推理: {img_path}")
        results = model.predict(img_path, conf=0.25, iou=0.45, verbose=True)
        r0 = results[0]
        n = len(r0.boxes) if r0.boxes is not None else 0
        vis = annotate(r0)

        n_kpt = 0
        if is_pose and r0.keypoints is not None and r0.keypoints.xy is not None:
            n_kpt = int(r0.keypoints.xy.shape[1]) if n else 0

        caption = f"{os.path.basename(img_path)}  tags={n}"
        if is_pose:
            caption += f"  kpts={n_kpt}/obj"
        cv2.putText(vis, caption, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        out_name = "pred_" + os.path.basename(img_path)
        out_path = os.path.join(OUT_DIR, out_name)
        save_image(out_path, vis)
        saved.append(out_path)
        print(f"  检测到 {n} 个目标" + (f"，每个 {n_kpt} 个关键点" if is_pose else ""))
        print(f"  已保存: {out_path}")

    print("\n完成。可视化结果：")
    for p in saved:
        print(f"  {p}")


if __name__ == "__main__":
    main()
