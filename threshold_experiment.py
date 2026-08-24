import os
import subprocess
import glob

# ==========================
# YOLOv7项目
# ==========================
yolo_dir = r"D:\yolov7_road_traffic_detection"

weights = r"weights\best.pt"
source = r"valid\images"

# ==========================
# 测试阈值
# ==========================
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

# ==========================
# 输出目录
# ==========================
result_root = os.path.join(
    yolo_dir,
    "runs",
    "threshold_experiment"
)

os.makedirs(
    result_root,
    exist_ok=True
)

print("=" * 60)
print("YOLOv7 Confidence Threshold Experiment")
print("=" * 60)
print()

# ==========================
# 逐个阈值运行YOLO
# ==========================
for threshold in thresholds:

    print()
    print("=" * 60)
    print(
        f"Testing confidence threshold: {threshold}"
    )
    print("=" * 60)

    exp_name = f"conf_{str(threshold).replace('.', '_')}"

    command = [
        r"D:\Anaconda_lun\envs\yolov7\python.exe",
        "detect.py",
        "--weights",
        weights,
        "--source",
        source,
        "--conf-thres",
        str(threshold),
        "--save-txt",
        "--save-conf",
        "--nosave",
        "--project",
        result_root,
        "--name",
        exp_name,
        "--exist-ok"
    ]

    print("Running YOLOv7...")

    subprocess.run(
        command,
        cwd=yolo_dir,
        check=True
    )

    # ==========================
    # 统计vehicles检测数量
    # ==========================
    label_dir = os.path.join(
        result_root,
        exp_name,
        "labels"
    )

    vehicle_count = 0
    total_detection = 0

    if os.path.exists(label_dir):

        label_files = glob.glob(
            os.path.join(
                label_dir,
                "*.txt"
            )
        )

        for label_file in label_files:

            with open(
                label_file,
                "r"
            ) as f:

                for line in f:

                    values = (
                        line.strip()
                        .split()
                    )

                    if len(values) < 6:
                        continue

                    class_id = int(
                        values[0]
                    )

                    total_detection += 1

                    # 11 = vehicles
                    if class_id == 11:
                        vehicle_count += 1

    print()
    print(
        f"Threshold: {threshold}"
    )
    print(
        f"Total detections: {total_detection}"
    )
    print(
        f"Vehicle detections: {vehicle_count}"
    )

print()
print("=" * 60)
print("Threshold experiment completed!")
print("=" * 60)