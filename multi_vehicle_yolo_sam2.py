import torch
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


# ============================================================
# 1. 路径配置
# ============================================================

# 原始图片
image_path = "images/car.jpg"

# YOLOv7 检测结果
yolo_label_path = (
    r"D:\yolov7_road_traffic_detection"
    r"\runs\detect\exp8\labels\car.txt"
)

# SAM2 模型
checkpoint = "checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"

# 输出目录
output_dir = "results/multi_vehicle"


# ============================================================
# 2. YOLO车辆置信度阈值
# ============================================================

threshold = 0.5


# ============================================================
# 3. 创建输出目录
# ============================================================

os.makedirs(output_dir, exist_ok=True)


# ============================================================
# 4. 加载 SAM2
# ============================================================

print("=" * 60)
print("Loading SAM2...")
print("=" * 60)

sam2_model = build_sam2(
    model_cfg,
    checkpoint
)

predictor = SAM2ImagePredictor(sam2_model)

print("SAM2 loaded!")


# ============================================================
# 5. 读取图片
# ============================================================

image = Image.open(image_path).convert("RGB")
image_np = np.array(image)

width, height = image.size

print()
print("Image size:", width, height)


# ============================================================
# 6. 设置 SAM2 图片
# ============================================================

predictor.set_image(image)


# ============================================================
# 7. 读取 YOLO 检测结果
# ============================================================

vehicle_boxes = []
vehicle_confidences = []

print()
print("=" * 60)
print("Reading YOLO detection results...")
print("=" * 60)

with open(yolo_label_path, "r") as f:

    for line in f:

        values = line.strip().split()

        # YOLO格式：
        # class cx cy w h confidence
        if len(values) < 6:
            print("Skip invalid YOLO line:", line.strip())
            continue

        class_id = int(values[0])

        # ====================================================
        # 11 = vehicles
        # ====================================================

        if class_id != 11:
            continue

        cx = float(values[1])
        cy = float(values[2])
        w = float(values[3])
        h = float(values[4])
        confidence = float(values[5])

        print(
            f"Detected vehicle: confidence={confidence:.3f}"
        )

        # ====================================================
        # 过滤低置信度车辆
        # ====================================================

        if confidence < threshold:

            print(
                f"Skip vehicle: confidence={confidence:.3f}"
            )

            continue

        print(
            f"Keep vehicle: confidence={confidence:.3f}"
        )

        # ====================================================
        # YOLO归一化坐标
        # 转换成图片像素坐标
        # ====================================================

        x1 = int((cx - w / 2) * width)
        y1 = int((cy - h / 2) * height)

        x2 = int((cx + w / 2) * width)
        y2 = int((cy + h / 2) * height)

        # ====================================================
        # 防止坐标越界
        # ====================================================

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))

        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        # ====================================================
        # 防止出现无效框
        # ====================================================

        if x2 <= x1 or y2 <= y1:

            print(
                "Skip invalid bounding box:",
                [x1, y1, x2, y2]
            )

            continue

        vehicle_boxes.append(
            [x1, y1, x2, y2]
        )

        vehicle_confidences.append(confidence)


# ============================================================
# 8. 输出检测结果统计
# ============================================================

print()
print("=" * 60)
print("YOLO detection summary")
print("=" * 60)

print(
    "Confidence threshold:",
    threshold
)

print(
    "Vehicles kept for SAM2:",
    len(vehicle_boxes)
)


# ============================================================
# 9. 如果没有车辆
# ============================================================

if len(vehicle_boxes) == 0:

    print()
    print("No vehicles detected.")
    exit()


# ============================================================
# 10. 创建所有车辆的总 mask
# ============================================================

all_vehicle_mask = np.zeros(
    (height, width),
    dtype=bool
)


# ============================================================
# 11. 逐辆车辆进行 SAM2 分割
# ============================================================

for i, box in enumerate(vehicle_boxes):

    print()
    print("=" * 60)
    print(f"Processing vehicle {i + 1}")
    print("=" * 60)

    print(
        "YOLO confidence:",
        f"{vehicle_confidences[i]:.3f}"
    )

    print(
        "Box:",
        box
    )

    # ========================================================
    # YOLO框转换成 numpy
    # ========================================================

    box_np = np.array(
        box,
        dtype=np.float32
    )

    # ========================================================
    # SAM2预测
    # ========================================================

    masks, scores, logits = predictor.predict(
        box=box_np
    )

    # ========================================================
    # 选择 SAM2 得分最高的 mask
    # ========================================================

    best_index = scores.argmax()

    best_mask = masks[best_index]

    best_score = scores[best_index]

    print(
        "SAM2 best score:",
        float(best_score)
    )

    print(
        "Mask shape:",
        best_mask.shape
    )

    # ========================================================
    # 加入总 mask
    # ========================================================

    all_vehicle_mask |= best_mask.astype(bool)


    # ========================================================
    # 保存单辆车 mask
    # ========================================================

    single_mask = (
        best_mask.astype(np.uint8) * 255
    )

    mask_image = Image.fromarray(
        single_mask
    )

    mask_path = os.path.join(
        output_dir,
        f"vehicle_{i + 1}_mask.png"
    )

    mask_image.save(
        mask_path
    )

    print(
        "Saved mask:",
        mask_path
    )


    # ========================================================
    # 12. 创建单辆车透明图
    # ========================================================

    alpha = (
        best_mask.astype(np.uint8) * 255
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


    # ========================================================
    # 13. 裁剪到车辆所在区域
    #
    # 这是本次最重要的修改！
    # ========================================================

    x1, y1, x2, y2 = box

    cropped_vehicle = full_cutout.crop(
        (
            x1,
            y1,
            x2,
            y2
        )
    )


    # ========================================================
    # 14. 保存单辆车 PNG
    # ========================================================

    cutout_path = os.path.join(
        output_dir,
        f"vehicle_{i + 1}.png"
    )

    cropped_vehicle.save(
        cutout_path
    )

    print(
        "Saved vehicle:",
        cutout_path
    )


# ============================================================
# 15. 保存所有车辆合并 mask
# ============================================================

print()
print("=" * 60)
print("Saving all vehicles...")
print("=" * 60)

alpha_all = (
    all_vehicle_mask.astype(np.uint8) * 255
)

rgba_all = np.dstack(
    (
        image_np,
        alpha_all
    )
)

all_cutout = Image.fromarray(
    rgba_all
)


# ============================================================
# 16. 保存所有车辆 PNG
# ============================================================

all_cutout_path = os.path.join(
    output_dir,
    "all_vehicles.png"
)

all_cutout.save(
    all_cutout_path
)

print(
    "Saved:",
    all_cutout_path
)


# ============================================================
# 17. 保存所有车辆 mask
# ============================================================

all_mask_path = os.path.join(
    output_dir,
    "all_vehicles_mask.png"
)

all_mask_image = Image.fromarray(
    alpha_all
)

all_mask_image.save(
    all_mask_path
)

print(
    "Saved:",
    all_mask_path
)


# ============================================================
# 18. 创建整体可视化结果
# ============================================================

print()
print("=" * 60)
print("Creating visualization...")
print("=" * 60)

plt.figure(
    figsize=(12, 8)
)

# 原图
plt.imshow(image)

# SAM2所有车辆 mask
plt.imshow(
    all_vehicle_mask,
    alpha=0.5
)


# ============================================================
# 19. 绘制 YOLO车辆框
# ============================================================

for i, box in enumerate(vehicle_boxes):

    x1, y1, x2, y2 = box

    rectangle = plt.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        fill=False,
        linewidth=2
    )

    plt.gca().add_patch(
        rectangle
    )

    plt.text(
        x1,
        y1,
        f"Vehicle {i + 1}",
        fontsize=12
    )


# ============================================================
# 20. 保存可视化结果
# ============================================================

plt.axis("off")

visual_path = os.path.join(
    output_dir,
    "multi_vehicle_result.png"
)

plt.savefig(
    visual_path,
    bbox_inches="tight",
    pad_inches=0
)

plt.show()


print(
    "Saved:",
    visual_path
)


# ============================================================
# 21. 最终结果
# ============================================================

print()
print("=" * 60)
print("Multi-vehicle segmentation completed!")
print("=" * 60)

print()
print("Output directory:")
print(output_dir)

print()
print("Generated files:")

for filename in sorted(
    os.listdir(output_dir)
):

    print(
        "  ",
        filename
    )

print()
print("Total vehicles:", len(vehicle_boxes))