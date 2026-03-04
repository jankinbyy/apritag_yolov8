import cv2
import numpy as np
from dt_apriltags import Detector
import os
import yaml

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
    2. 绘制检测框并保存为灰度图到 april_dataset_grayscale/images
    3. 生成 YOLO 格式标注文件到 april_dataset_grayscale/labels
    4. 更新 data.yaml
    """
    # 初始化检测器
    at_detector = Detector(
        searchpath=['apriltags'],
        families=TAG_FAMILY,
        nthreads=4,
        quad_decimate=1.0,
        quad_sigma=0.0,
        refine_edges=1,
        decode_sharpening=0.25,
        debug=0
    )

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

    processed_count = 0
    detected_count = 0
    total_tags = 0

    for idx, img_file in enumerate(image_files, 1):
        img_path = os.path.join(ORIGIN_DATA_DIR, img_file)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"[{idx}/{len(image_files)}] 跳过：无法读取 {img_file}")
            continue

        # 转为灰度图
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 检测 AprilTag
        tags = at_detector.detect(
            gray,
            estimate_tag_pose=False,
            camera_params=None,
            tag_size=None
        )

        # 在灰度图上绘制检测框（需要转为3通道才能绘制彩色）
        img_annotated_color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for tag in tags:
            # 四个角点
            corners = np.array(tag.corners, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img_annotated_color, [corners], isClosed=True, color=(0, 255, 0), thickness=2)

            # 在中心写 ID
            center = np.mean(tag.corners, axis=0).astype(int)
            cv2.putText(img_annotated_color, f"ID:{tag.tag_id}", (center[0]-20, center[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # 转回灰度图保存（训练用纯灰度图）
        img_annotated_gray = cv2.cvtColor(img_annotated_color, cv2.COLOR_BGR2GRAY)

        # 保存图片和标注
        base_name = os.path.splitext(img_file)[0]
        save_img_path = os.path.join(SAVE_DIR, IMG_SUBDIR, f"{base_name}.jpg")
        save_lbl_path = os.path.join(SAVE_DIR, LBL_SUBDIR, f"{base_name}.txt")

        # 保存灰度图
        cv2.imwrite(save_img_path, gray)  # 保存原始灰度图（不带标注）

        # 生成 YOLO 格式标注
        h, w = gray.shape
        with open(save_lbl_path, 'w') as f:
            for tag in tags:
                # 边界框：min-max -> xywh 归一化
                x_min, y_min = np.min(tag.corners, axis=0)
                x_max, y_max = np.max(tag.corners, axis=0)
                cx = (x_min + x_max) / 2 / w
                cy = (y_min + y_max) / 2 / h
                bw = (x_max - x_min) / w
                bh = (y_max - y_min) / h

                # class_id x_center y_center width height (class=0 for AprilTag)
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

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
    创建/更新 data.yaml 文件，用于 YOLOv8 灰度图训练
    """
    yaml_path = os.path.join(SAVE_DIR, "data.yaml")
    
    # 获取绝对路径
    abs_dataset_path = os.path.abspath(SAVE_DIR)
    
    # 创建配置字典
    data_config = {
        'path': abs_dataset_path,
        'train': 'images',
        'val': 'images',
        'names': {0: 'apriltag'},
        'nc': 1,
        'ch': 1  # 关键：设置为单通道（灰度图）
    }
    
    with open(yaml_path, 'w', encoding='utf-8') as f:
        # 添加注释
        f.write("# AprilTag 灰度图数据集配置文件\n")
        f.write("# 用于 YOLOv8 训练\n\n")
        yaml.dump(data_config, f, allow_unicode=True, default_flow_style=False)
    
    print(f"\ndata.yaml 已更新: {yaml_path}")
    print("配置内容:")
    print(f"  path: {abs_dataset_path}")
    print(f"  通道数 (ch): 1 (灰度图)")
    print(f"  类别数 (nc): 1")


if __name__ == "__main__":
    print("=== AprilTag 灰度图数据集生成工具 ===")
    print(f"原始数据目录: {ORIGIN_DATA_DIR}")
    print(f"输出数据集目录: {SAVE_DIR}")
    print(f"AprilTag 家族: {TAG_FAMILY}")
    print(f"图片格式: 灰度图（单通道）\n")
    
    # 批量处理 origin_data 中的所有图片，保存为灰度图
    process_origin_data_batch_grayscale()
    
    print("\n灰度图数据集生成完成！")
    print("可以使用 train_mode_grayscale.py 开始训练。")
