import torch
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


# 模型路径
checkpoint = "checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"


# 加载 SAM2
print("Loading SAM2...")
sam2_model = build_sam2(model_cfg, checkpoint)

predictor = SAM2ImagePredictor(sam2_model)

print("Model loaded!")


# 读取图片
image = Image.open("images/car.jpg")
image = image.convert("RGB")

predictor.set_image(image)


# 点击车辆位置
# 这里需要根据你的图片大小调整
input_point = [
    [1000, 600],  # 车门
    [900, 650],   # 车身左侧
    [1100, 650]   # 车身右侧
]

input_label = [
    1,
    1,
    1
]


# 预测mask
masks, scores, logits = predictor.predict(
    point_coords=input_point,
    point_labels=input_label
)


print("Mask generated!")
print("Mask shape:", masks.shape)
print("Score:", scores)


# 显示结果
plt.figure(figsize=(10, 10))

plt.imshow(image)


best_mask = masks[scores.argmax()]

print("Best score:", scores.max())

plt.figure(figsize=(10,10))

plt.imshow(image)

plt.imshow(
    best_mask,
    alpha=0.5
)

plt.scatter(
    input_point[0][0],
    input_point[0][1],
    color="red",
    marker="*",
    s=200
)

plt.axis("off")

plt.savefig(
    "results/car_sam2_result.png",
    bbox_inches="tight"
)

plt.show()

print("Saved: car_sam2_result.png")
# =========================
# 生成透明背景车辆 PNG
# =========================

os.makedirs("results", exist_ok=True)

# 原图转 numpy
image_np = np.array(image)

# 创建透明通道 alpha
alpha = (best_mask * 255).astype(np.uint8)

# 添加 alpha 通道
rgba = np.dstack((image_np, alpha))

# 保存透明PNG
cutout = Image.fromarray(rgba)

cutout.save(
    "results/car_cutout.png"
)

print("Saved: results/car_cutout.png")