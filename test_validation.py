from ultralytics import YOLO
from pathlib import Path
from collections import Counter


def main():
    model_path = 'runs/detect/runs/qassim/QassimFood_Model_x/weights/best.pt'
    data_yaml = 'Data/QassimFood_YOLO_v11.v3i.yolov11/data.yaml'
    valid_images = 'Data/QassimFood_YOLO_v11.v3i.yolov11/valid/images'
    valid_labels = 'Data/QassimFood_YOLO_v11.v3i.yolov11/valid/labels'

    model = YOLO(model_path)
    class_names = model.names

    print("=" * 70)
    print("STEP 1 - Running predictions on the 63 validation images")
    print("=" * 70)

    results = model.predict(
        source=valid_images,
        conf=0.25,
        iou=0.5,
        imgsz=800,
        augment=True,
        save=True,
        project='runs/detect/runs/qassim',
        name='QassimFood_Model_x_test63',
        exist_ok=True,
        verbose=False,
    )

    predicted_counts = Counter()
    images_no_detection = []

    for r in results:
        img_name = Path(r.path).name
        if len(r.boxes) == 0:
            images_no_detection.append(img_name)
            continue
        for box in r.boxes:
            predicted_counts[class_names[int(box.cls)]] += 1

    ground_truth_counts = Counter()
    for label_file in Path(valid_labels).glob('*.txt'):
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls_id = int(parts[0])
                    ground_truth_counts[class_names[cls_id]] += 1

    print(f"\nProcessed {len(results)} images.")
    print(f"Annotated images saved to: runs/detect/runs/qassim/QassimFood_Model_x_test63/")

    print("\n" + "=" * 70)
    print("STEP 2 - Predicted vs Ground Truth instance counts")
    print("=" * 70)
    print(f"\n{'Class':<12} {'Ground Truth':>14} {'Predicted':>12} {'Difference':>12}")
    print("-" * 52)
    for cls in sorted(class_names.values()):
        gt = ground_truth_counts.get(cls, 0)
        pr = predicted_counts.get(cls, 0)
        diff = pr - gt
        sign = "+" if diff >= 0 else ""
        print(f"{cls:<12} {gt:>14} {pr:>12} {sign}{diff:>11}")
    print("-" * 52)
    total_gt = sum(ground_truth_counts.values())
    total_pr = sum(predicted_counts.values())
    print(f"{'TOTAL':<12} {total_gt:>14} {total_pr:>12} {total_pr - total_gt:+12d}")

    if images_no_detection:
        print(f"\nImages with no detection ({len(images_no_detection)}):")
        for name in images_no_detection:
            print(f"   - {name}")

    print("\n" + "=" * 70)
    print("STEP 3 - Official validation metrics (with TTA)")
    print("=" * 70)

    metrics = model.val(
        data=data_yaml,
        imgsz=800,
        augment=True,
        conf=0.001,
        iou=0.6,
        device=0,
        workers=0,
        plots=True,
        split='val',
        project='runs/detect/runs/qassim',
        name='QassimFood_Model_x_metrics63',
        exist_ok=True,
        verbose=False,
    )

    print(f"\n{'Class':<12} {'Precision':>10} {'Recall':>10} {'mAP50':>10} {'mAP50-95':>10}")
    print("-" * 56)
    print(f"{'all':<12} {metrics.box.mp:>10.4f} {metrics.box.mr:>10.4f} {metrics.box.map50:>10.4f} {metrics.box.map:>10.4f}")
    print("-" * 56)
    for i, cls_name in class_names.items():
        p = metrics.box.p[i] if i < len(metrics.box.p) else 0
        r = metrics.box.r[i] if i < len(metrics.box.r) else 0
        ap50 = metrics.box.ap50[i] if i < len(metrics.box.ap50) else 0
        ap = metrics.box.ap[i] if i < len(metrics.box.ap) else 0
        print(f"{cls_name:<12} {p:>10.4f} {r:>10.4f} {ap50:>10.4f} {ap:>10.4f}")

    print("\n" + "=" * 70)
    print("Done.")
    print("=" * 70)


if __name__ == '__main__':
    main()
