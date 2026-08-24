import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# ============================================================
# YOLOv7 + SAM2 GitHub Project Visualization
# ============================================================

print("=" * 70)
print("YOLOv7 + SAM2 GitHub Project Visualization")
print("=" * 70)


# ============================================================
# 1. 路径配置
# ============================================================

# 原始图片
image_dir = r"D:\sam2\images\batch"

# YOLOv7 检测结果
yolo_label_dir = (
    r"D:\yolov7_road_traffic_detection"
    r"\runs\detect\exp10\labels"
)

# SAM2 分割结果
sam2_result_dir = (
    r"D:\sam2\results\batch_vehicle"
)

# GitHub 展示结果
output_dir = (
    r"D:\sam2\results\github_visualization"
)

os.makedirs(
    output_dir,
    exist_ok=True
)


# ============================================================
# 2. 参数
# ============================================================

# YOLOv7 COCO 类别：
# car = 2
VEHICLE_CLASS_ID = 2

# YOLO 置信度阈值
CONF_THRESHOLD = 0.5


# ============================================================
# 3. 不同车辆的显示颜色
# ============================================================

COLORS = [
    (1.0, 0.2, 0.2),
    (0.2, 0.8, 1.0),
    (0.2, 1.0, 0.4),
    (1.0, 0.7, 0.1),
    (0.8, 0.3, 1.0),
    (0.1, 1.0, 0.9),
    (1.0, 0.3, 0.7),
    (0.6, 1.0, 0.2),
    (1.0, 0.5, 0.2),
    (0.3, 0.5, 1.0),
    (0.9, 0.2, 0.5),
    (0.4, 1.0, 0.7),
]


# ============================================================
# 4. 查找图片
# ============================================================

image_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)

image_files = [
    filename
    for filename in sorted(
        os.listdir(image_dir)
    )
    if filename.lower().endswith(
        image_extensions
    )
]


print()
print(
    "Images found:",
    len(image_files)
)

for filename in image_files:
    print(
        "   ",
        filename
    )


# ============================================================
# 5. 逐张图片处理
# ============================================================

for image_index, image_filename in enumerate(
    image_files
):

    print()
    print("=" * 70)

    print(
        f"Processing "
        f"{image_index + 1}/{len(image_files)}: "
        f"{image_filename}"
    )

    print("=" * 70)


    # --------------------------------------------------------
    # 图片名称
    # --------------------------------------------------------

    image_name = os.path.splitext(
        image_filename
    )[0]


    # --------------------------------------------------------
    # 文件路径
    # --------------------------------------------------------

    image_path = os.path.join(
        image_dir,
        image_filename
    )

    yolo_label_path = os.path.join(
        yolo_label_dir,
        image_name + ".txt"
    )

    sam2_dir = os.path.join(
        sam2_result_dir,
        image_name
    )


    # ========================================================
    # 6. 读取原始图片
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
    # 7. 读取 YOLOv7 检测结果
    # ========================================================

    detections = []


    if not os.path.exists(
        yolo_label_path
    ):

        print()
        print(
            "WARNING: YOLO label not found:"
        )

        print(
            yolo_label_path
        )

    else:

        with open(
            yolo_label_path,
            "r"
        ) as f:

            for line in f:

                values = line.strip().split()


                # YOLO 格式：
                #
                # class
                # cx
                # cy
                # width
                # height
                # confidence

                if len(values) < 6:
                    continue


                class_id = int(
                    values[0]
                )


                # COCO:
                # car = 2

                if class_id != VEHICLE_CLASS_ID:
                    continue


                cx = float(
                    values[1]
                )

                cy = float(
                    values[2]
                )

                w = float(
                    values[3]
                )

                h = float(
                    values[4]
                )

                confidence = float(
                    values[5]
                )


                # ------------------------------------------------
                # 置信度过滤
                # ------------------------------------------------

                if confidence < CONF_THRESHOLD:
                    continue


                # ------------------------------------------------
                # YOLO normalized coordinates
                # 转换成像素坐标
                # ------------------------------------------------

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


                # ------------------------------------------------
                # 防止坐标超出图片
                # ------------------------------------------------

                x1 = max(
                    0,
                    min(
                        x1,
                        width - 1
                    )
                )

                y1 = max(
                    0,
                    min(
                        y1,
                        height - 1
                    )
                )

                x2 = max(
                    0,
                    min(
                        x2,
                        width
                    )
                )

                y2 = max(
                    0,
                    min(
                        y2,
                        height
                    )
                )


                # ------------------------------------------------
                # 保存检测结果
                # ------------------------------------------------

                detections.append(
                    {
                        "box": [
                            x1,
                            y1,
                            x2,
                            y2
                        ],
                        "confidence": confidence
                    }
                )


    print()
    print(
        "Vehicles detected:",
        len(detections)
    )


    # ========================================================
    # 8. 读取 SAM2 分割结果
    # ========================================================

    sam2_masks = []


    for i in range(
        len(detections)
    ):

        vehicle_path = os.path.join(
            sam2_dir,
            f"vehicle_{i + 1}.png"
        )


        # ----------------------------------------------------
        # 检查文件
        # ----------------------------------------------------

        if not os.path.exists(
            vehicle_path
        ):

            print()
            print(
                "WARNING: SAM2 result not found:"
            )

            print(
                vehicle_path
            )

            sam2_masks.append(
                None
            )

            continue


        # ----------------------------------------------------
        # 读取车辆透明 PNG
        # ----------------------------------------------------

        vehicle_image = Image.open(
            vehicle_path
        ).convert("RGBA")


        vehicle_np = np.array(
            vehicle_image
        )


        # ----------------------------------------------------
        # Alpha 通道就是 SAM2 mask
        # ----------------------------------------------------

        alpha = vehicle_np[
            :,
            :,
            3
        ]


        local_mask = (
            alpha > 127
        )


        # ====================================================
        # 关键修复
        #
        # vehicle_X.png 是局部车辆图片，
        # 不是整张原图。
        #
        # 所以必须把局部 mask 放回原图。
        # ====================================================

        x1, y1, x2, y2 = (
            detections[i]["box"]
        )


        # ----------------------------------------------------
        # 创建完整原图尺寸 mask
        # ----------------------------------------------------

        full_mask = np.zeros(
            (
                height,
                width
            ),
            dtype=bool
        )


        # ----------------------------------------------------
        # 获取局部 mask 尺寸
        # ----------------------------------------------------

        mask_h, mask_w = (
            local_mask.shape
        )


        # ----------------------------------------------------
        # 获取 YOLO box 尺寸
        # ----------------------------------------------------

        box_w = max(
            1,
            x2 - x1
        )

        box_h = max(
            1,
            y2 - y1
        )


        # ====================================================
        # 如果局部 mask 和 YOLO box 尺寸不一样
        # 调整 mask 大小
        # ====================================================

        if (
            mask_w != box_w
            or mask_h != box_h
        ):

            local_mask_image = Image.fromarray(
                (
                    local_mask.astype(
                        np.uint8
                    )
                    * 255
                )
            )


            local_mask_image = (
                local_mask_image.resize(
                    (
                        box_w,
                        box_h
                    ),
                    Image.Resampling.NEAREST
                )
            )


            local_mask = (
                np.array(
                    local_mask_image
                )
                > 127
            )


        # ====================================================
        # 再次确认尺寸
        # ====================================================

        actual_h = min(
            box_h,
            local_mask.shape[0]
        )

        actual_w = min(
            box_w,
            local_mask.shape[1]
        )


        # ====================================================
        # 放回原图
        # ====================================================

        full_mask[
            y1:y1 + actual_h,
            x1:x1 + actual_w
        ] = local_mask[
            :actual_h,
            :actual_w
        ]


        # ----------------------------------------------------
        # 保存完整 mask
        # ----------------------------------------------------

        sam2_masks.append(
            full_mask
        )


    # ========================================================
    # 9. 创建三栏展示图
    #
    # Original
    # YOLOv7
    # YOLOv7 + SAM2
    # ========================================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(20, 7)
    )


    # ========================================================
    # 第一栏
    # Original Image
    # ========================================================

    axes[0].imshow(
        image
    )

    axes[0].set_title(
        "Original Image",
        fontsize=17,
        fontweight="bold"
    )

    axes[0].axis(
        "off"
    )


    # ========================================================
    # 第二栏
    # YOLOv7 Detection
    # ========================================================

    axes[1].imshow(
        image
    )


    for i, detection in enumerate(
        detections
    ):

        x1, y1, x2, y2 = (
            detection["box"]
        )

        confidence = (
            detection["confidence"]
        )


        # ----------------------------------------------------
        # YOLO 检测框
        # ----------------------------------------------------

        rectangle = Rectangle(
            (
                x1,
                y1
            ),
            x2 - x1,
            y2 - y1,
            fill=False,
            linewidth=2
        )


        axes[1].add_patch(
            rectangle
        )


        # ----------------------------------------------------
        # YOLO 标签
        # ----------------------------------------------------

        label_y = max(
            y1 + 15,
            15
        )


        axes[1].text(
            x1,
            label_y,
            (
                f"Car {i + 1} "
                f"{confidence:.2f}"
            ),
            fontsize=8,
            fontweight="bold",
            bbox=dict(
                alpha=0.75
            )
        )


    axes[1].set_title(
        "YOLOv7 Vehicle Detection",
        fontsize=17,
        fontweight="bold"
    )

    axes[1].axis(
        "off"
    )


    # ========================================================
    # 第三栏
    # YOLOv7 + SAM2
    # ========================================================

    axes[2].imshow(
        image
    )


    for i, mask in enumerate(
        sam2_masks
    ):

        if mask is None:
            continue


        # ----------------------------------------------------
        # 获取颜色
        # ----------------------------------------------------

        color = COLORS[
            i % len(COLORS)
        ]


        # ----------------------------------------------------
        # 创建彩色透明 overlay
        # ----------------------------------------------------

        overlay = np.zeros(
            (
                height,
                width,
                4
            ),
            dtype=float
        )


        overlay[
            :,
            :,
            0
        ] = color[0]

        overlay[
            :,
            :,
            1
        ] = color[1]

        overlay[
            :,
            :,
            2
        ] = color[2]


        # ----------------------------------------------------
        # Alpha
        # ----------------------------------------------------

        overlay[
            :,
            :,
            3
        ] = (
            mask.astype(
                float
            )
            * 0.45
        )


        # ----------------------------------------------------
        # 显示 mask
        # ----------------------------------------------------

        axes[2].imshow(
            overlay
        )


        # ----------------------------------------------------
        # 绘制 SAM2 分割轮廓
        # ----------------------------------------------------

        axes[2].contour(
            mask.astype(
                float
            ),
            levels=[0.5],
            linewidths=2
        )


        # ----------------------------------------------------
        # 找到车辆 mask 的位置
        # ----------------------------------------------------

        ys, xs = np.where(
            mask
        )


        if len(xs) == 0:
            continue


        min_x = xs.min()
        min_y = ys.min()


        # ----------------------------------------------------
        # Vehicle ID
        # ----------------------------------------------------

        axes[2].text(
            min_x,
            max(
                min_y + 15,
                15
            ),
            f"Car {i + 1}",
            fontsize=8,
            fontweight="bold",
            bbox=dict(
                alpha=0.75
            )
        )


    axes[2].set_title(
        "YOLOv7 + SAM2 Segmentation",
        fontsize=17,
        fontweight="bold"
    )

    axes[2].axis(
        "off"
    )


    # ========================================================
    # 10. 总标题
    # ========================================================

    fig.suptitle(
        (
            "YOLOv7 + SAM2 Vehicle Segmentation\n"
            + image_filename
        ),
        fontsize=22,
        fontweight="bold"
    )


    plt.tight_layout()


    # ========================================================
    # 11. 保存 GitHub 展示图
    # ========================================================

    output_path = os.path.join(
        output_dir,
        image_name + "_github.png"
    )


    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )


    plt.close()


    print()
    print(
        "Saved:",
        output_path
    )


# ============================================================
# 12. 完成
# ============================================================

print()
print("=" * 70)
print("GITHUB VISUALIZATION COMPLETED!")
print("=" * 70)

print()
print(
    "Output directory:"
)

print(
    output_dir
)

print()
print(
    "Generated files:"
)

for filename in sorted(
    os.listdir(output_dir)
):

    print(
        "   ",
        filename
    )

print()
print(
    "Done!"
)