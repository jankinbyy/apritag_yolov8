import cv2
import numpy as np
from dt_apriltags import Detector
import os

from data_generate import tag_to_yolo_pose_line, build_data_yaml_content

# ====================== 配置 ======================
TAG_FAMILY = 'tag36h11'
ORIGIN_DATA_DIR = "origin_data"
SAVE_DIR = "april_dataset_grayscale"  # 灰度图数据集目录
IMG_SUBDIR = "images"
LBL_SUBDIR = "labels"
os.makedirs(os.path.join(SAVE_DIR, IMG_SUBDIR), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, LBL_SUBDIR), exist_ok=True)


def process_origin_data_batch_grayscale():
    """
    批量处理 origin_data 目录中的所有图片，保存为灰度图：
    1. 使用 dt-apriltags 检测 AprilTag
    2. 保存原始灰度图到 april_dataset_grayscale/images
    3. 生成 YOLO-pose 标注文件到 april_dataset_grayscale/labels
    4. 更新 data.yaml
    """
    # 初始化检测器
    def create_detector():
        return Detector(
            searchpath=['apriltags'],
            families=TAG_FAMILY,
            nthreads=1,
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

    print(f"找到 {len(image_files)} 张图片，开始处理为灰度图...")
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

        cv2.imwrite(save_img_path, gray)

        h, w = gray.shape
        with open(save_lbl_path, 'w') as f:
            for tag in tags:
                f.write(tag_to_yolo_pose_line(tag, w, h) + "\n")

        processed_count += 1
        if len(tags) > 0:
            detected_count += 1
            total_tags += len(tags)
            print(f"[{idx}/{len(image_files)}] {img_file}: 检测到 {len(tags)} 个 AprilTag (灰度图)")
        else:
            print(f"[{idx}/{len(image_files)}] {img_file}: 未检测到 AprilTag")

    print(f"\n处理完成！")
    print(f"总处理: {processed_count} 张图片")
    print(f"检测到标签: {detected_count} 张图片，共 {total_tags} 个 AprilTag")
    print(f"结果保存在: {SAVE_DIR}/")
    print(f"图片格式: 灰度图（单通道）")

    # 更新 data.yaml
    update_data_yaml()


def update_data_yaml():
    """
    创建/更新 data.yaml 文件，用于 YOLOv8n-pose 灰度图训练
    """
    yaml_path = os.path.join(SAVE_DIR, "data.yaml")
    abs_dataset_path = os.path.abspath(SAVE_DIR)
    yaml_content = build_data_yaml_content(
        abs_dataset_path,
        extra_lines="ch: 1  # 单通道灰度图"
    )

    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    print(f"\ndata.yaml 已更新: {yaml_path}")
    print("配置内容:")
    print(yaml_content)


if __name__ == "__main__":
    print("=== AprilTag 灰度图 YOLO-pose 数据集生成工具 ===")
    print(f"原始数据目录: {ORIGIN_DATA_DIR}")
    print(f"输出数据集目录: {SAVE_DIR}")
    print(f"AprilTag 家族: {TAG_FAMILY}")
    print("模型: YOLOv8n-pose（4 角点关键点）")
    print(f"图片格式: 灰度图（单通道）\n")

    process_origin_data_batch_grayscale()

    print("\n灰度图数据集生成完成！")
    print("可以使用 train_mode_grayscale.py 开始训练。")
