import os
import glob


# ============================================================
# YOLOv7 Vehicles Confidence Threshold Experiment
# ============================================================


# ============================================================
# 路径
# ============================================================

yolo_dir = r"D:\yolov7_road_traffic_detection"

# 真实标签
ground_truth_dir = os.path.join(
    yolo_dir,
    "valid",
    "labels"
)

# YOLO不同confidence threshold生成的预测标签
prediction_root = os.path.join(
    yolo_dir,
    "runs",
    "threshold_experiment"
)


# ============================================================
# 实验参数
# ============================================================

# 要测试的confidence threshold
thresholds = [
    0.3,
    0.4,
    0.5,
    0.6,
    0.7
]

# 11 = vehicles
VEHICLE_CLASS = 11

# IoU阈值
IOU_THRESHOLD = 0.5


# ============================================================
# YOLO预测框
#
# 格式：
#
# class cx cy width height confidence
#
# 例如：
#
# 11 0.655469 0.457812 0.0828125 0.071875 0.900391
#
# ============================================================

def yolo_to_xyxy(values):

    cx = float(values[1])
    cy = float(values[2])

    w = float(values[3])
    h = float(values[4])

    x1 = cx - w / 2
    y1 = cy - h / 2

    x2 = cx + w / 2
    y2 = cy + h / 2

    return [
        x1,
        y1,
        x2,
        y2
    ]


# ============================================================
# 真实polygon转换成外接矩形
#
# 真实标签格式：
#
# class x1 y1 x2 y2 x3 y3 ...
#
# 例如：
#
# 11
# 0.053 0.568
# 0.214 0.568
# 0.210 0.536
# ...
#
# 我们取：
#
# xmin
# ymin
# xmax
# ymax
#
# ============================================================

def polygon_to_xyxy(values):

    # 去掉class_id
    coords = [
        float(v)
        for v in values[1:]
    ]

    # 如果坐标数量不是偶数
    if len(coords) < 6 or len(coords) % 2 != 0:
        return None

    # x坐标
    xs = coords[0::2]

    # y坐标
    ys = coords[1::2]

    x1 = min(xs)
    y1 = min(ys)

    x2 = max(xs)
    y2 = max(ys)

    return [
        x1,
        y1,
        x2,
        y2
    ]


# ============================================================
# 计算IoU
# ============================================================

def calculate_iou(box1, box2):

    # 交集区域
    x1 = max(
        box1[0],
        box2[0]
    )

    y1 = max(
        box1[1],
        box2[1]
    )

    x2 = min(
        box1[2],
        box2[2]
    )

    y2 = min(
        box1[3],
        box2[3]
    )

    intersection_width = max(
        0,
        x2 - x1
    )

    intersection_height = max(
        0,
        y2 - y1
    )

    intersection = (
        intersection_width
        *
        intersection_height
    )

    # box1面积
    area1 = (
        max(
            0,
            box1[2] - box1[0]
        )
        *
        max(
            0,
            box1[3] - box1[1]
        )
    )

    # box2面积
    area2 = (
        max(
            0,
            box2[2] - box2[0]
        )
        *
        max(
            0,
            box2[3] - box2[1]
        )
    )

    # 并集
    union = (
        area1
        +
        area2
        -
        intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# 读取真实标签
#
# 注意：
# 你的真实标签是polygon格式
# ============================================================

def load_ground_truth(label_file):

    boxes = []

    if not os.path.exists(label_file):
        return boxes

    with open(
        label_file,
        "r"
    ) as f:

        for line in f:

            values = (
                line.strip()
                .split()
            )

            # polygon至少需要：
            #
            # class + 3个点
            #
            # 也就是至少7个数字
            if len(values) < 7:
                continue

            class_id = int(
                values[0]
            )

            # 只研究vehicles
            if class_id != VEHICLE_CLASS:
                continue

            box = polygon_to_xyxy(
                values
            )

            if box is None:
                continue

            boxes.append(
                box
            )

    return boxes


# ============================================================
# 读取YOLO预测
#
# 格式：
#
# class cx cy w h confidence
# ============================================================

def load_predictions(label_file):

    predictions = []

    if not os.path.exists(label_file):
        return predictions

    with open(
        label_file,
        "r"
    ) as f:

        for line in f:

            values = (
                line.strip()
                .split()
            )

            # YOLO预测必须至少6个值
            if len(values) < 6:
                continue

            class_id = int(
                values[0]
            )

            # 只研究vehicles
            if class_id != VEHICLE_CLASS:
                continue

            confidence = float(
                values[5]
            )

            box = yolo_to_xyxy(
                values
            )

            predictions.append(
                (
                    confidence,
                    box
                )
            )

    return predictions


# ============================================================
# 单张图片计算TP / FP / FN
# ============================================================

def evaluate_image(
    ground_truth,
    predictions
):

    tp = 0
    fp = 0

    # 已经匹配的真实车辆
    matched_gt = set()

    # 按confidence从高到低排序
    predictions = sorted(
        predictions,
        key=lambda x: x[0],
        reverse=True
    )

    # 遍历所有预测车辆
    for confidence, pred_box in predictions:

        best_iou = 0.0
        best_gt_index = -1

        # 和所有未匹配真实车辆比较
        for gt_index, gt_box in enumerate(
            ground_truth
        ):

            # 已经被其他预测框匹配
            if gt_index in matched_gt:
                continue

            iou = calculate_iou(
                pred_box,
                gt_box
            )

            if iou > best_iou:

                best_iou = iou
                best_gt_index = gt_index

        # IoU >= 0.5
        # 判定为TP
        if (
            best_iou >= IOU_THRESHOLD
            and best_gt_index >= 0
        ):

            tp += 1

            matched_gt.add(
                best_gt_index
            )

        else:

            # 没有匹配到真实车辆
            # 判定为FP
            fp += 1

    # 没有被预测到的真实车辆
    fn = (
        len(ground_truth)
        -
        len(matched_gt)
    )

    return (
        tp,
        fp,
        fn
    )


# ============================================================
# 主程序
# ============================================================

print("=" * 70)

print(
    "YOLOv7 Vehicles Confidence Threshold Experiment"
)

print("=" * 70)

print()


# ============================================================
# 找到验证集真实标签
# ============================================================

gt_files = glob.glob(
    os.path.join(
        ground_truth_dir,
        "*.txt"
    )
)

print(
    "Validation label files:",
    len(gt_files)
)

print(
    "Vehicle class:",
    VEHICLE_CLASS
)

print(
    "IoU threshold:",
    IOU_THRESHOLD
)

print()


# ============================================================
# 输出表头
# ============================================================

print("=" * 70)

print(
    f"{'Threshold':<12}"
    f"{'TP':<10}"
    f"{'FP':<10}"
    f"{'FN':<10}"
    f"{'Precision':<15}"
    f"{'Recall':<15}"
)

print("=" * 70)


# ============================================================
# 开始测试不同threshold
# ============================================================

for threshold in thresholds:

    # 例如：
    #
    # 0.5
    #
    # 转换成：
    #
    # conf_0_5

    experiment_name = (
        "conf_"
        +
        str(threshold).replace(
            ".",
            "_"
        )
    )

    prediction_dir = os.path.join(
        prediction_root,
        experiment_name,
        "labels"
    )

    # --------------------------------------------------------
    # 检查预测目录
    # --------------------------------------------------------

    if not os.path.exists(
        prediction_dir
    ):

        print(
            f"{threshold:<12.1f}"
            "Prediction directory not found"
        )

        continue

    total_tp = 0
    total_fp = 0
    total_fn = 0

    # --------------------------------------------------------
    # 遍历验证集
    # --------------------------------------------------------

    for gt_file in gt_files:

        # 文件名
        filename = os.path.basename(
            gt_file
        )

        # 对应预测文件
        prediction_file = os.path.join(
            prediction_dir,
            filename
        )

        # 读取真实车辆
        gt_boxes = load_ground_truth(
            gt_file
        )

        # 读取预测车辆
        pred_boxes = load_predictions(
            prediction_file
        )

        # 计算TP / FP / FN
        tp, fp, fn = evaluate_image(
            gt_boxes,
            pred_boxes
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

    # ========================================================
    # Precision
    #
    # Precision = TP / (TP + FP)
    # ========================================================

    if (
        total_tp
        +
        total_fp
        >
        0
    ):

        precision = (
            total_tp
            /
            (
                total_tp
                +
                total_fp
            )
        )

    else:

        precision = 0.0

    # ========================================================
    # Recall
    #
    # Recall = TP / (TP + FN)
    # ========================================================

    if (
        total_tp
        +
        total_fn
        >
        0
    ):

        recall = (
            total_tp
            /
            (
                total_tp
                +
                total_fn
            )
        )

    else:

        recall = 0.0

    # ========================================================
    # 输出结果
    # ========================================================

    print(
        f"{threshold:<12.1f}"
        f"{total_tp:<10}"
        f"{total_fp:<10}"
        f"{total_fn:<10}"
        f"{precision:<15.4f}"
        f"{recall:<15.4f}"
    )


# ============================================================
# 完成
# ============================================================

print("=" * 70)

print()

print(
    "Threshold metrics experiment completed!"
)

print()

print(
    "Note:"
)

print(
    "Ground truth polygons were converted "
    "to bounding boxes before IoU calculation."
)

print()