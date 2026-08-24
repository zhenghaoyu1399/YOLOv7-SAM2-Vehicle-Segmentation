import torch
import numpy as np
import os

from PIL import Image
import matplotlib.pyplot as plt

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


# ==========================
# SAM2配置
# ==========================

checkpoint = "checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"


print("Loading SAM2...")

sam2_model = build_sam2(
    model_cfg,
    checkpoint
)

predictor = SAM2ImagePredictor(
    sam2_model
)

print("SAM2 loaded!")


# ==========================
# 图片
# ==========================

image_path = "images/car.jpg"

image = Image.open(image_path).convert("RGB")

width, height = image.size

print("Image size:", width, height)


predictor.set_image(image)


# ==========================
# YOLO车辆框
# 类别11 vehicles
# ==========================

# YOLO输出:
# 11 cx cy w h

yolo_box = [
    0.534027,
    0.585901,
    0.589639,
    0.365079
]


cx, cy, w, h = yolo_box


# 转换成像素坐标

x1 = int((cx - w/2) * width)
y1 = int((cy - h/2) * height)

x2 = int((cx + w/2) * width)
y2 = int((cy + h/2) * height)


box = np.array(
    [x1, y1, x2, y2]
)


print("SAM2 box:", box)


# ==========================
# SAM2 box prompt
# ==========================

masks, scores, logits = predictor.predict(
    box=box
)


print("Masks:", masks.shape)
print("Scores:", scores)


best_mask = masks[
    scores.argmax()
]


print(
    "Best score:",
    scores.max()
)


# ==========================
# 保存可视化
# ==========================

os.makedirs(
    "results",
    exist_ok=True
)


plt.figure(figsize=(10,10))

plt.imshow(image)

plt.imshow(
    best_mask,
    alpha=0.5
)

plt.axis("off")


plt.savefig(
    "results/yolo_sam2_result.png",
    bbox_inches="tight"
)


# ==========================
# 保存透明车辆
# ==========================

image_np = np.array(image)

alpha = (
    best_mask * 255
).astype(np.uint8)


rgba = np.dstack(
    (
        image_np,
        alpha
    )
)


cutout = Image.fromarray(
    rgba
)


cutout.save(
    "results/yolo_sam2_car.png"
)


print("Saved:")
print("results/yolo_sam2_result.png")
print("results/yolo_sam2_car.png")