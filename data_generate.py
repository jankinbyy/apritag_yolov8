import cv2
import numpy as np
from dt_apriltags import Detector  # 主库
import os
import time

# ====================== 配置 ======================
TAG_FAMILY = 'tag36h11'          # 常用家族：tag36h11, tag25h9, tag16h5 等
ORIGIN_DATA_DIR = "origin_data"  # 原始图片目录
SAVE_DIR = "april_dataset"       # 保存数据集的根目录
IMG_SUBDIR = "images"
LBL_SUBDIR = "labels"
os.makedirs(os.path.join(SAVE_DIR, IMG_SUBDIR), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, LBL_SUBDIR), exist_ok=True)

# YOLO pose：4 个角点，每个 (x, y, visibility)
# dt-apriltags 角点顺序：绕 tag 逆时针，从左下角开始
#   0: bottom-left, 1: bottom-right, 2: top-right, 3: top-left
KPT_SHAPE = [4, 3]
FLIP_IDX = [1, 0, 3, 2]  # 水平翻转时 BL<->BR, TR<->TL


def tag_to_yolo_pose_line(tag, img_w, img_h, class_id=0):
    """
    将 AprilTag 检测结果转为 YOLOv8-pose 标注行：
    class cx cy w h x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4
    坐标均归一化到 [0, 1]；visibility: 2=可见, 1=越界/遮挡
    """
    corners = np.asarray(tag.corners, dtype=np.float64).reshape(-1, 2)
    if corners.shape[0] != 4:
        raise ValueError(f"期望 4 个角点，实际得到 {corners.shape[0]}")

    x_min = float(np.clip(corners[:, 0].min(), 0, img_w))
    y_min = float(np.clip(corners[:, 1].min(), 0, img_h))
    x_max = float(np.clip(corners[:, 0].max(), 0, img_w))
    y_max = float(np.clip(corners[:, 1].max(), 0, img_h))

    bw = (x_max - x_min) / img_w
    bh = (y_max - y_min) / img_h
    cx = (x_min + x_max) / 2.0 / img_w
    cy = (y_min + y_max) / 2.0 / img_h

    fields = [str(class_id), f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for x, y in corners:
        vis = 2 if (0 <= x <= img_w and 0 <= y <= img_h) else 1
        xn = float(np.clip(x / img_w, 0.0, 1.0))
        yn = float(np.clip(y / img_h, 0.0, 1.0))
        fields.extend([f"{xn:.6f}", f"{yn:.6f}", str(vis)])
    return " ".join(fields)


def build_data_yaml_content(abs_dataset_path, train="images", val="images", extra_lines=""):
    extra = f"{extra_lines.rstrip()}\n" if extra_lines else ""
    return f"""# AprilTag Pose 数据集配置文件
# 用于 YOLOv8n-pose 训练
# 关键点顺序（AprilTag 角点，逆时针，从左下开始）:
#   0: bottom-left, 1: bottom-right, 2: top-right, 3: top-left

path: {abs_dataset_path}  # 数据集根目录（绝对路径）
train: {train}  # 训练图片目录（相对于 path）
val: {val}    # 验证图片目录（相对于 path）

# Pose 关键点
kpt_shape: [{KPT_SHAPE[0]}, {KPT_SHAPE[1]}]
flip_idx: [{FLIP_IDX[0]}, {FLIP_IDX[1]}, {FLIP_IDX[2]}, {FLIP_IDX[3]}]

# 类别定义
names:
  0: apriltag  # class 0: AprilTag

# 类别数量
nc: 1
{extra}"""


def generate_sample_tag(tag_id=0, size=200, save_path="sample_tag.png"):
    """
    注意：dt-apriltags 本身不提供生成 tag 的功能。
    这里仍用 ArUco 生成示例（仅作演示），实际请使用：
    https://github.com/AprilRobotics/apriltag 生成 tag36h11 的 png/svg，
    或在线工具：https://april.eecs.umich.edu/software/apriltag.html
    """
    print("警告：dt-apriltags 不带生成器，这里用 ArUco 模拟生成（ID不对应）")
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    tag_img = cv2.aruco.generateImageMarker(aruco_dict, tag_id, size, borderBits=1)
    cv2.imwrite(save_path, tag_img)
    print(f"示例 tag (ArUco 模拟) 已保存至: {save_path}")
    return tag_img


def detect_and_annotate_apriltag(image_path=None, use_camera=False):
    """
    使用 dt-apriltags 检测 AprilTag，并可选自动标注保存为 YOLO pose 格式
    """
    # 初始化检测器
    at_detector = Detector(
        searchpath=['apriltags'],
        families=TAG_FAMILY,
        nthreads=1,               # 多线程在连续检测时可能触发 C 库段错误
        quad_decimate=1.0,
        quad_sigma=0.0,
        refine_edges=1,
        decode_sharpening=0.25,
        debug=0
    )

    cap = None
    frame_count = 0

    if image_path:
        img = cv2.imread(image_path)
        if img is None:
            print(f"错误：无法读取图片 {image_path}")
            return
        images = [img]
    elif use_camera:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("错误：无法打开摄像头")
            return
        images = None  # 实时模式
    else:
        print("必须指定 image_path 或 use_camera=True")
        return

    print(f"使用 AprilTag 家族: {TAG_FAMILY}")
    print("按 's' 保存当前帧 + YOLO-pose 标注（仅摄像头模式有效）")
    print("按 'q' 退出")

    while True:
        if use_camera:
            ret, img = cap.read()
            if not ret:
                print("无法读取摄像头帧")
                break
        else:
            # 单张图片只处理一次
            if frame_count > 0:
                break
            img = images[0]

        frame_count += 1
        img_raw = img.copy()

        # 转为灰度图（dt-apriltags 需要 uint8 灰度）
        gray = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY)

        # 检测
        tags = at_detector.detect(
            gray,
            estimate_tag_pose=False,   # 如需姿态估计，设 True 并提供 camera_params 和 tag_size
            camera_params=None,
            tag_size=None
        )

        # 绘制结果（仅用于显示，不写入训练集）
        for tag in tags:
            corners = np.array(tag.corners, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [corners], isClosed=True, color=(0, 255, 0), thickness=3)

            for i, (x, y) in enumerate(tag.corners):
                pt = (int(x), int(y))
                cv2.circle(img, pt, 4, (255, 0, 0), -1)
                cv2.putText(img, str(i), (pt[0] + 4, pt[1] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            center = np.mean(tag.corners, axis=0).astype(int)
            cv2.putText(img, f"ID:{tag.tag_id}", (center[0]-20, center[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            print(f"检测到 AprilTag ID={tag.tag_id}, 家族={tag.tag_family}, Hamming={tag.hamming}")

        if len(tags) == 0:
            print("未检测到 AprilTag")

        # 显示
        cv2.imshow("AprilTag Detection (dt-apriltags)", img)

        # 按键处理
        key = cv2.waitKey(1 if use_camera else 0) & 0xFF

        if key == ord('q'):
            break

        # 按 s 保存标注（仅摄像头模式）
        if key == ord('s') and use_camera:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            img_name = f"img_{timestamp}.jpg"
            lbl_name = f"img_{timestamp}.txt"

            img_path = os.path.join(SAVE_DIR, IMG_SUBDIR, img_name)
            lbl_path = os.path.join(SAVE_DIR, LBL_SUBDIR, lbl_name)

            cv2.imwrite(img_path, img_raw)

            h, w = img_raw.shape[:2]
            with open(lbl_path, 'w') as f:
                for tag in tags:
                    f.write(tag_to_yolo_pose_line(tag, w, h) + "\n")

            print(f"已保存图像: {img_path}")
            print(f"已保存标注: {lbl_path}  (YOLO-pose, 4 keypoints)")

    # 释放资源
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


def process_origin_data_batch():
    """
    批量处理 origin_data 目录中的所有图片：
    1. 使用 dt-apriltags 检测 AprilTag
    2. 保存原始图片到 april_dataset/images（不绘制标注，避免标签泄漏）
    3. 生成 YOLO-pose 标注文件到 april_dataset/labels
    4. 更新 data.yaml
    """
    # 初始化检测器
    def create_detector():
        return Detector(
            searchpath=['apriltags'],
            families=TAG_FAMILY,
            nthreads=1,  # 多线程连续检测可能触发 C 库段错误
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
            debug=0
        )

    at_detector = create_detector()

    # 获取所有图片文件
    if not os.path.exists(ORIGIN_DATA_DIR):
        print(f"错误：{ORIGIN_DATA_DIR} 目录不存在")
        return

    image_files = [f for f in os.listdir(ORIGIN_DATA_DIR) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    if not image_files:
        print(f"警告：{ORIGIN_DATA_DIR} 目录中没有找到图片文件")
        return

    print(f"找到 {len(image_files)} 张图片，开始处理...")
    print(f"使用 AprilTag 家族: {TAG_FAMILY}")
    print("标注格式: YOLOv8-pose (bbox + 4 角点)")

    processed_count = 0
    detected_count = 0
    total_tags = 0

    for idx, img_file in enumerate(image_files, 1):
        img_path = os.path.join(ORIGIN_DATA_DIR, img_file)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"[{idx}/{len(image_files)}] 跳过：无法读取 {img_file}")
            continue

        gray = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

        tags = at_detector.detect(
            gray,
            estimate_tag_pose=False,
            camera_params=None,
            tag_size=None
        )

        # 保存图片和标注
        base_name = os.path.splitext(img_file)[0]
        save_img_path = os.path.join(SAVE_DIR, IMG_SUBDIR, f"{base_name}.jpg")
        save_lbl_path = os.path.join(SAVE_DIR, LBL_SUBDIR, f"{base_name}.txt")

        cv2.imwrite(save_img_path, img)

        h, w = img.shape[:2]
        with open(save_lbl_path, 'w') as f:
            for tag in tags:
                f.write(tag_to_yolo_pose_line(tag, w, h) + "\n")

        processed_count += 1
        if len(tags) > 0:
            detected_count += 1
            total_tags += len(tags)
            print(f"[{idx}/{len(image_files)}] {img_file}: 检测到 {len(tags)} 个 AprilTag")
        else:
            print(f"[{idx}/{len(image_files)}] {img_file}: 未检测到 AprilTag")

    print(f"\n处理完成！")
    print(f"总处理: {processed_count} 张图片")
    print(f"检测到标签: {detected_count} 张图片，共 {total_tags} 个 AprilTag")
    print(f"结果保存在: {SAVE_DIR}/")

    # 更新 data.yaml
    update_data_yaml()


def update_data_yaml():
    """
    创建/更新 data.yaml 文件，用于 YOLOv8n-pose 训练
    """
    yaml_path = os.path.join(SAVE_DIR, "data.yaml")
    abs_dataset_path = os.path.abspath(SAVE_DIR)
    yaml_content = build_data_yaml_content(abs_dataset_path)

    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    print(f"\ndata.yaml 已更新: {yaml_path}")
    print("配置内容:")
    print(yaml_content)


if __name__ == "__main__":
    print("=== AprilTag YOLO-pose 数据集生成工具 ===")
    print(f"原始数据目录: {ORIGIN_DATA_DIR}")
    print(f"输出数据集目录: {SAVE_DIR}")
    print(f"AprilTag 家族: {TAG_FAMILY}")
    print("模型: YOLOv8n-pose（4 角点关键点）\n")

    # 批量处理 origin_data 中的所有图片
    process_origin_data_batch()

    print("\n数据集生成完成！请运行 split_dataset.py 划分训练/验证集，再用 train_mode.py 训练。")
