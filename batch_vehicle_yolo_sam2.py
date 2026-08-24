import os
import numpy as np
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


# ============================================================
# 1. 路径配置
# ============================================================

# 批量图片目录
image_dir = r"D:\sam2\images\batch"

# YOLOv7 批量检测结果目录
yolo_label_dir = (
    r"D:\yolov7_road_traffic_detection"
    r"\runs\detect\exp10\labels"
)

# SAM2 模型
checkpoint = "checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"

# 最终输出目录
output_root = r"D:\sam2\results\batch_vehicle"


# ============================================================
# 2. YOLO置信度阈值
# ============================================================

threshold = 0.5


# ============================================================
# 3. 创建输出目录
# ============================================================

os.makedirs(
    output_root,
    exist_ok=True
)


# ============================================================
# 4. 加载 SAM2
# ============================================================

print("=" * 70)
print("Loading SAM2...")
print("=" * 70)

sam2_model = build_sam2(
    model_cfg,
    checkpoint
)

predictor = SAM2ImagePredictor(
    sam2_model
)

print("SAM2 loaded!")


# ============================================================
# 5. 获取图片列表
# ============================================================

image_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)

image_files = []

for filename in sorted(
    os.listdir(image_dir)
):

    if filename.lower().endswith(
        image_extensions
    ):

        image_files.append(
            filename
        )


print()
print("=" * 70)
print("Images found:", len(image_files))
print("=" * 70)

for filename in image_files:
    print("  ", filename)


# ============================================================
# 6. 逐张图片处理
# ============================================================

for image_index, image_filename in enumerate(
    image_files
):

    print()
    print()
    print("#" * 70)
    print(
        f"Processing image "
        f"{image_index + 1}/{len(image_files)}"
    )
    print(
        f"Image: {image_filename}"
    )
    print("#" * 70)


    # ========================================================
    # 图片路径
    # ========================================================

    image_path = os.path.join(
        image_dir,
        image_filename
    )


    # ========================================================
    # YOLO label 文件
    # ========================================================

    image_name = os.path.splitext(
        image_filename
    )[0]

    yolo_label_path = os.path.join(
        yolo_label_dir,
        image_name + ".txt"
    )


    # ========================================================
    # 检查 YOLO label
    # ========================================================

    if not os.path.exists(
        yolo_label_path
    ):

        print(
            "WARNING: YOLO label not found:"
        )

        print(
            yolo_label_path
        )

        print(
            "Skip this image."
        )

        continue


    # ========================================================
    # 创建当前图片输出目录
    # ========================================================

    image_output_dir = os.path.join(
        output_root,
        image_name
    )

    os.makedirs(
        image_output_dir,
        exist_ok=True
    )


    # ========================================================
    # 读取图片
    # ========================================================

    image = Image.open(
        image_path
    ).convert("RGB")

    image_np = np.array(
        image
    )

    width, height = image.size

    print(
        "Image size:",
        width,
        height
    )


    # ========================================================
    # 设置 SAM2 图片
    # ========================================================

    predictor.set_image(
        image
    )


    # ========================================================
    # 读取 YOLO 检测结果
    # ========================================================

    vehicle_boxes = []
    vehicle_confidences = []


    print()
    print(
        "Reading YOLO detections..."
    )


    with open(
        yolo_label_path,
        "r"
    ) as f:

        for line in f:

            values = line.strip().split()

            # YOLO:
            # class cx cy w h confidence

            if len(values) < 6:

                print(
                    "Skip invalid line:",
                    line.strip()
                )

                continue


            class_id = int(
                values[0]
            )


            # =================================================
            # COCO:
            # 2 = car
            # =================================================

            if class_id != 2:
                continue


            cx = float(values[1])
            cy = float(values[2])
            w = float(values[3])
            h = float(values[4])
            confidence = float(values[5])


            print(
                f"Detected vehicle: "
                f"confidence={confidence:.3f}"
            )


            # =================================================
            # confidence过滤
            # =================================================

            if confidence < threshold:

                print(
                    f"Skip vehicle: "
                    f"confidence={confidence:.3f}"
                )

                continue


            print(
                f"Keep vehicle: "
                f"confidence={confidence:.3f}"
            )


            # =================================================
            # YOLO归一化坐标
            # → 图片像素坐标
            # =================================================

            x1 = int(
                (cx - w / 2) * width
            )

            y1 = int(
                (cy - h / 2) * height
            )

            x2 = int(
                (cx + w / 2) * width
            )

            y2 = int(
                (cy + h / 2) * height
            )


            # =================================================
            # 防止越界
            # =================================================

            x1 = max(
                0,
                min(x1, width - 1)
            )

            y1 = max(
                0,
                min(y1, height - 1)
            )

            x2 = max(
                0,
                min(x2, width - 1)
            )

            y2 = max(
                0,
                min(y2, height - 1)
            )


            # =================================================
            # 检查框
            # =================================================

            if x2 <= x1 or y2 <= y1:

                print(
                    "Invalid bounding box."
                )

                continue


            vehicle_boxes.append(
                [x1, y1, x2, y2]
            )

            vehicle_confidences.append(
                confidence
            )


    # ========================================================
    # 输出车辆数量
    # ========================================================

    print()
    print(
        "Vehicles kept for SAM2:",
        len(vehicle_boxes)
    )


    # ========================================================
    # 没有车辆
    # ========================================================

    if len(vehicle_boxes) == 0:

        print(
            "No vehicles detected."
        )

        continue


    # ========================================================
    # 所有车辆总mask
    # ========================================================

    all_vehicle_mask = np.zeros(
        (height, width),
        dtype=bool
    )


    # ========================================================
    # 逐辆车辆 SAM2 分割
    # ========================================================

    for i, box in enumerate(
        vehicle_boxes
    ):

        print()
        print(
            "-" * 70
        )

        print(
            f"Processing vehicle "
            f"{i + 1}/{len(vehicle_boxes)}"
        )

        print(
            "YOLO confidence:",
            f"{vehicle_confidences[i]:.3f}"
        )

        print(
            "Box:",
            box
        )


        # ====================================================
        # YOLO框
        # ====================================================

        box_np = np.array(
            box,
            dtype=np.float32
        )


        # ====================================================
        # SAM2预测
        # ====================================================

        masks, scores, logits = predictor.predict(
            box=box_np
        )


        # ====================================================
        # 选择最佳mask
        # ====================================================

        best_index = scores.argmax()

        best_mask = masks[
            best_index
        ]

        best_score = scores[
            best_index
        ]


        print(
            "SAM2 best score:",
            float(best_score)
        )


        # ====================================================
        # 加入总mask
        # ====================================================

        all_vehicle_mask |= (
            best_mask.astype(bool)
        )


        # ====================================================
        # 保存单车mask
        # ====================================================

        mask_array = (
            best_mask.astype(
                np.uint8
            ) * 255
        )

        mask_image = Image.fromarray(
            mask_array
        )


        mask_path = os.path.join(
            image_output_dir,
            f"vehicle_{i + 1}_mask.png"
        )


        mask_image.save(
            mask_path
        )


        # ====================================================
        # 创建透明车辆
        # ====================================================

        alpha = (
            best_mask.astype(
                np.uint8
            ) * 255
        )


        rgba = np.dstack(
            (
                image_np,
                alpha
            )
        )


        full_cutout = Image.fromarray(
            rgba
        )


        # ====================================================
        # 裁剪车辆
        # ====================================================

        x1, y1, x2, y2 = box


        cropped_vehicle = full_cutout.crop(
            (
                x1,
                y1,
                x2,
                y2
            )
        )


        # ====================================================
        # 保存单车
        # ====================================================

        vehicle_path = os.path.join(
            image_output_dir,
            f"vehicle_{i + 1}.png"
        )


        cropped_vehicle.save(
            vehicle_path
        )


        print(
            "Saved:",
            vehicle_path
        )


    # ========================================================
    # 保存所有车辆
    # ========================================================

    alpha_all = (
        all_vehicle_mask.astype(
            np.uint8
        ) * 255
    )


    rgba_all = np.dstack(
        (
            image_np,
            alpha_all
        )
    )


    all_vehicle_image = Image.fromarray(
        rgba_all
    )


    all_vehicle_path = os.path.join(
        image_output_dir,
        "all_vehicles.png"
    )


    all_vehicle_image.save(
        all_vehicle_path
    )


    print(
        "Saved:",
        all_vehicle_path
    )


    # ========================================================
    # 保存总mask
    # ========================================================

    all_mask_path = os.path.join(
        image_output_dir,
        "all_vehicles_mask.png"
    )


    Image.fromarray(
        alpha_all
    ).save(
        all_mask_path
    )


    # ========================================================
    # 当前图片处理完成
    # ========================================================

    print()
    print(
        f"Finished: {image_filename}"
    )

    print(
        "Vehicles:",
        len(vehicle_boxes)
    )


# ============================================================
# 7. 全部完成
# ============================================================

print()
print()
print("=" * 70)
print("BATCH VEHICLE SEGMENTATION COMPLETED!")
print("=" * 70)

print(
    "Output:",
    output_root
)