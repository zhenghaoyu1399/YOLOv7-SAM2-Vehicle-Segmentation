# YOLOv7 + SAM2 Vehicle Segmentation

一个基于 **YOLOv7 + SAM2** 的车辆检测与实例分割项目。

本项目将目标检测与提示式分割结合起来，形成完整的车辆视觉处理流程：

```text
Input Image
     ↓
YOLOv7 Vehicle Detection
     ↓
Bounding Box + Confidence
     ↓
Confidence Filtering
     ↓
SAM2 Prompt
     ↓
Vehicle Instance Segmentation
     ↓
Vehicle Mask / Transparent PNG
     ↓
Visualization
```

核心思想：

> **YOLOv7 负责“找车”，SAM2 负责“分车”。**

---

## ✨ 项目特点

* 使用 YOLOv7 检测图像中的车辆
* 根据 YOLOv7 的 Bounding Box 自动生成 SAM2 Prompt
* 使用 SAM2 对每辆车辆进行实例级分割
* 支持单张图片处理
* 支持文件夹批量处理
* 支持 YOLOv7 置信度阈值过滤
* 输出单车辆 Mask
* 输出透明背景车辆 PNG
* 输出多车辆合并 Mask
* 提供 Original / YOLOv7 / YOLOv7 + SAM2 三阶段可视化结果
* 支持 NVIDIA GPU + CUDA 加速

---

## 🧠 YOLOv7 + SAM2 工作流程

```text
                  Input Image
                       │
                       ▼
                  ┌─────────┐
                  │ YOLOv7  │
                  └─────────┘
                       │
                       ▼
              Vehicle Detection
                       │
             ┌─────────┴─────────┐
             │                   │
        Bounding Box        Confidence
             │                   │
             └─────────┬─────────┘
                       │
                Confidence Filter
                       │
                       ▼
                  ┌─────────┐
                  │  SAM2   │
                  └─────────┘
                       │
                       ▼
              Vehicle Instance Mask
                       │
            ┌──────────┼──────────┐
            │          │          │
            ▼          ▼          ▼
        Mask PNG   Transparent   Visualization
                    Vehicle
```

### 简单理解

YOLOv7 可以告诉系统：

```text
这里有一辆车
```

并给出一个矩形框：

```text
Bounding Box
```

SAM2 再利用这个 Bounding Box 作为 Prompt，进一步判断：

```text
矩形框中的哪些像素真正属于车辆
```

最终得到更加精确的车辆 Mask。

---

# 📊 项目效果

本项目使用以下 4 张车辆场景图片进行测试：

```text
porsche1.png
porsche2.png
porsche3.png
porsche4.png
```

当前测试结果：

| Image        | Vehicle Instances |
| ------------ | ----------------: |
| porsche1.png |                11 |
| porsche2.png |                 2 |
| porsche3.png |                 3 |
| porsche4.png |                 4 |
| **Total**    |            **20** |

其中 `porsche1.png` 共处理 11 个车辆实例。

默认 YOLOv7 置信度阈值为：

```text
0.5
```

即：

```text
confidence < 0.5
        ↓
      Skip

confidence >= 0.5
        ↓
      SAM2
```

例如：

```text
0.278 → Skip
0.775 → Keep
```

---

# 🖼️ 可视化结果

项目提供三阶段可视化：

```text
Original Image
      ↓
YOLOv7 Vehicle Detection
      ↓
YOLOv7 + SAM2 Segmentation
```

每张展示图用于直观比较：

1. 原始图片
2. YOLOv7 车辆检测框
3. YOLOv7 + SAM2 车辆分割结果

### Porsche 1

![Porsche 1](assets/demo/porsche1_github.png)

### Porsche 2

![Porsche 2](assets/demo/porsche2_github.png)

### Porsche 3

![Porsche 3](assets/demo/porsche3_github.png)

### Porsche 4

![Porsche 4](assets/demo/porsche4_github.png)

---

# 🏗️ 项目结构

当前仓库是在 SAM2 官方项目基础上加入 YOLOv7 车辆检测与分割相关代码。

核心新增代码包括：

```text
D:\sam2
│
├── README.md
├── .gitignore
│
├── batch_vehicle_yolo_sam2.py
├── multi_vehicle_yolo_sam2.py
├── test_image_sam2.py
├── threshold_experiment.py
├── threshold_metrics.py
├── visualize_yolo_sam2.py
├── yolo_sam2.py
│
├── assets/
│   ├── model_diagram.png
│   ├── sa_v_dataset.jpg
│   └── demo/
│       ├── porsche1_github.png
│       ├── porsche2_github.png
│       ├── porsche3_github.png
│       └── porsche4_github.png
│
├── checkpoints/
│   ├── download_ckpts.sh
│   └── sam2.1_hiera_small.pt
│
├── images/
│   ├── car.jpg
│   └── batch/
│       ├── porsche1.png
│       ├── porsche2.png
│       ├── porsche3.png
│       └── porsche4.png
│
├── results/
│   ├── batch_vehicle/
│   ├── github_visualization/
│   ├── multi_vehicle/
│   └── paper_visualization/
│
├── sam2/
├── demo/
├── notebooks/
├── training/
├── tools/
└── sav_dataset/
```

其中：

```text
batch_vehicle_yolo_sam2.py
```

用于批量车辆分割。

```text
multi_vehicle_yolo_sam2.py
```

用于单张图片中的多车辆 YOLOv7 + SAM2 分割。

```text
visualize_yolo_sam2.py
```

用于生成 GitHub 项目展示图片。

```text
threshold_experiment.py
threshold_metrics.py
```

用于研究 YOLOv7 车辆检测的置信度阈值。

---

# 💻 环境

## Hardware

本项目实际测试环境：

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
GPU Memory: 8 GB
OS: Windows
```

## Software

主要环境：

```text
Python: 3.10.x
PyTorch: 2.6.0+cu124
CUDA: 12.4 PyTorch build
OpenCV: 5.0.0
```

SAM2 使用：

```text
sam2.1_hiera_small.pt
```

---

# 📦 安装

## 1. 创建 Conda 环境

```bash
conda create -n sam2 python=3.10 -y
conda activate sam2
```

---

## 2. 安装 PyTorch

根据自己的 NVIDIA GPU 和 CUDA 环境安装对应版本的 PyTorch。

检查 CUDA 是否可用：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

如果 GPU 正常，应看到类似：

```text
2.6.0+cu124
True
```

---

## 3. 安装项目依赖

进入项目目录：

```bash
cd D:\sam2
```

安装项目：

```bash
pip install -e .
```

其他常用依赖：

```bash
pip install opencv-python
pip install pandas
pip install requests
pip install scipy
pip install matplotlib
```

如果 PyPI 连接速度较慢，可以使用国内镜像，例如：

```bash
pip install opencv-python -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

# 📥 模型

## YOLOv7

项目使用 YOLOv7 预训练模型：

```text
yolov7.pt
```

模型文件不需要提交到 GitHub。

`.gitignore` 已经忽略：

```text
*.pt
```

使用时将模型放在本地对应位置，并在代码中配置路径。

---

## SAM2

项目使用：

```text
sam2.1_hiera_small.pt
```

当前模型位于：

```text
checkpoints/
└── sam2.1_hiera_small.pt
```

同样，由于模型文件较大，GitHub 不提交该权重。

SAM2 配置：

```text
sam2/configs/sam2.1/sam2.1_hiera_s.yaml
```

---

# 🚗 使用方法

## 方法一：单张图片

可以运行：

```bash
python multi_vehicle_yolo_sam2.py
```

程序主要完成：

```text
读取图片
   ↓
YOLOv7 Vehicle Detection
   ↓
Confidence Filtering
   ↓
获取 Vehicle Bounding Box
   ↓
SAM2 Segmentation
   ↓
保存 Vehicle Mask
   ↓
保存透明车辆图片
```

---

## 方法二：批量车辆分割

首先准备图片：

```text
images/
└── batch/
    ├── porsche1.png
    ├── porsche2.png
    ├── porsche3.png
    └── porsche4.png
```

然后运行：

```bash
python batch_vehicle_yolo_sam2.py
```

输出结果保存在：

```text
results/batch_vehicle/
```

例如：

```text
results/batch_vehicle/
└── porsche1/
    ├── vehicle_1.png
    ├── vehicle_1_mask.png
    ├── vehicle_2.png
    ├── vehicle_2_mask.png
    ├── ...
    ├── vehicle_11.png
    ├── vehicle_11_mask.png
    ├── all_vehicles.png
    └── all_vehicles_mask.png
```

---

# 🔍 YOLOv7 置信度阈值

本项目默认：

```python
CONF_THRESHOLD = 0.5
```

工作逻辑：

```text
YOLOv7 Detection
       │
       ▼
Confidence < 0.5
       │
       ▼
     Ignore


YOLOv7 Detection
       │
       ▼
Confidence >= 0.5
       │
       ▼
     Keep
       │
       ▼
      SAM2
```

这样可以先过滤低置信度检测结果，再把较可靠的车辆 Bounding Box 交给 SAM2。

---

# 📈 阈值实验

项目提供：

```text
threshold_experiment.py
threshold_metrics.py
```

用于分析不同 YOLOv7 confidence threshold 对 Precision 和 Recall 的影响。

核心思想：

```text
Low Threshold
    ↓
更多目标进入 SAM2
    ↓
Recall 可能提高
    ↓
但 False Positive 也可能增加
```

而较高阈值：

```text
High Threshold
    ↓
过滤更多低置信度目标
    ↓
Precision 可能提高
    ↓
但 Recall 可能下降
```

因此置信度阈值需要根据实际任务进行选择。

---

# 🎯 YOLOv7 与 SAM2 的作用区别

## YOLOv7

YOLOv7 主要输出：

```text
Class
Confidence
Bounding Box
```

例如：

```text
Vehicle
Confidence = 0.963
Bounding Box = [x1, y1, x2, y2]
```

YOLOv7 解决的是：

> **目标在哪里？**

---

## SAM2

SAM2 使用 YOLOv7 的 Bounding Box 作为 Prompt。

```text
YOLO Bounding Box
       ↓
      SAM2
       ↓
Vehicle Mask
```

SAM2 解决的是：

> **这个目标具体占据哪些像素？**

因此，两者结合后：

```text
YOLOv7
Detection
+
SAM2
Segmentation
=
Vehicle Instance Segmentation
```

---

# 🧪 当前实验结果

当前项目已经完成：

```text
YOLOv7 Vehicle Detection
          +
Confidence Threshold
          +
SAM2 Prompt-based Segmentation
```

测试数据：

```text
porsche1.png
porsche2.png
porsche3.png
porsche4.png
```

当前处理车辆实例：

```text
porsche1 → 11
porsche2 → 2
porsche3 → 3
porsche4 → 4

Total → 20
```

SAM2 输出的 score 用于描述模型对候选 mask 的评分。

注意：

> SAM2 score 不等同于目标检测中的 Precision、Recall 或 IoU。

---

# 📁 Git 管理

本项目不提交大型模型和实验生成文件。

`.gitignore` 忽略：

```text
*.pt
*.pth
*.onnx
results/
images/
runs/
__pycache__/
*.egg-info/
```

其中：

```text
images/
```

保存本地测试图片。

```text
results/
```

保存实验和生成结果。

这些文件不会上传到 GitHub。

项目最终用于 GitHub 展示的精选结果图片位于：

```text
assets/demo/
```

因此 README 可以直接显示这些图片。

---

# ⚠ PyTorch 兼容性

部分较旧的 YOLOv7 代码使用：

```python
torch.load()
```

而 PyTorch 2.6 修改了 `torch.load()` 默认的 `weights_only` 行为。

如果加载可信的 YOLOv7 权重时出现类似：

```text
_pickle.UnpicklingError:
Weights only load failed
```

需要根据实际报错检查对应的模型加载代码。

对于可信来源的模型文件，可以根据 YOLOv7 代码情况使用：

```python
torch.load(
    w,
    map_location=map_location,
    weights_only=False
)
```

不要对来源不明的模型文件关闭安全限制。

---

# 🚀 后续扩展

当前项目完成：

```text
YOLOv7
   +
SAM2
   ↓
Vehicle Instance Segmentation
```

后续可以进一步扩展。

## 1. 视频车辆分割

```text
Video
  ↓
YOLOv7
  ↓
SAM2
  ↓
Frame-by-frame Segmentation
```

---

## 2. 车辆跟踪

可以加入：

```text
ByteTrack
```

实现：

```text
Vehicle ID
+
Vehicle Mask
+
Trajectory
```

---

## 3. 车辆面积统计

利用 SAM2 Mask 计算：

```text
Vehicle Pixel Area
```

可以进一步进行：

```text
Vehicle Size Analysis
```

---

## 4. 特定车辆提取

自动生成：

```text
vehicle_1.png
vehicle_2.png
vehicle_3.png
...
```

用于：

* 车辆检索
* 车辆分类
* 图像分析
* 后续视觉任务

---

# 📌 项目总结

本项目实现了一个完整的：

```text
YOLOv7 + SAM2
Vehicle Detection & Instance Segmentation Pipeline
```

核心流程：

```text
Input Image
     ↓
YOLOv7 Vehicle Detection
     ↓
Vehicle Bounding Boxes
     ↓
Confidence Filtering
     ↓
SAM2 Prompt
     ↓
Vehicle Instance Masks
     ↓
Transparent Vehicle Extraction
     ↓
Visualization
```

其中：

**YOLOv7**

负责：

```text
Object Detection
Bounding Box
Confidence
```

**SAM2**

负责：

```text
Prompt-based Segmentation
Pixel-level Vehicle Mask
Instance Segmentation
```

最终形成：

```text
YOLOv7 Detection
        ↓
Bounding Box Prompt
        ↓
SAM2 Segmentation
        ↓
Vehicle Instance Mask
```

---

# ⭐ Project Core

> **Detection tells us where the vehicle is, while segmentation tells us which pixels belong to the vehicle.**

本项目的核心并不是简单地分别运行 YOLOv7 和 SAM2，而是将：

```text
YOLOv7 Detection
        ↓
Bounding Box Prompt
        ↓
SAM2 Segmentation
```

组合成一个自动化的车辆实例分割流程。

---

# 📄 License

本仓库包含 SAM2 原项目代码及相关组件。

YOLOv7、SAM2 及其预训练模型分别遵循各自原项目的许可证和使用条款。

本仓库主要用于：

* 学习
* 实验
* 计算机视觉项目展示
* YOLOv7 + SAM2 方法验证

使用第三方代码时，请遵守对应项目的许可证。

---

# 👤 Author

**YOLOv7 + SAM2 Vehicle Segmentation**

Computer Vision Project

Built with:

```text
Python
PyTorch
YOLOv7
SAM2
OpenCV
NumPy
Matplotlib
```
