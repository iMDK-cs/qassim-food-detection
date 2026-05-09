from ultralytics import YOLO
from pathlib import Path
from collections import Counter
import time

MODEL_PATH = 'runs/detect/runs/qassim/QassimFood_Model_x/weights/best.pt'
VALID_IMAGES = 'Data/QassimFood_YOLO_v11.v3i.yolov11/valid/images'
VALID_LABELS = 'Data/QassimFood_YOLO_v11.v3i.yolov11/valid/labels'


def get_ground_truth(class_names):
    counts = Counter()
    for label_file in Path(VALID_LABELS).glob('*.txt'):
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls_id = int(parts[0])
                    counts[class_names[cls_id]] += 1
    return counts


def run_config(model, name, conf, iou, agnostic_nms, augment, imgsz):
    print(f"\n--- {name} ---")
    print(f"  conf={conf}  iou={iou}  agnostic_nms={agnostic_nms}  augment={augment}  imgsz={imgsz}")

    t0 = time.time()
    results = model.predict(
        source=VALID_IMAGES,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        agnostic_nms=agnostic_nms,
        augment=augment,
        device=0,
        verbose=False,
    )
    elapsed = time.time() - t0

    counts = Counter()
    for r in results:
        for box in r.boxes:
            counts[model.names[int(box.cls)]] += 1

    return counts, elapsed, len(results)


def print_table(gt, configs):
    classes = sorted(gt.keys())
    headers = ['Class', 'GT'] + [name for name, _, _ in configs]

    col_widths = [max(len(h), 10) for h in headers]
    fmt = "  ".join(f"{{:<{w}}}" for w in col_widths)

    print("\n" + fmt.format(*headers))
    print("-" * (sum(col_widths) + 2 * (len(col_widths) - 1)))
    for cls in classes:
        row = [cls, str(gt[cls])] + [str(counts.get(cls, 0)) for _, counts, _ in configs]
        print(fmt.format(*row))
    print("-" * (sum(col_widths) + 2 * (len(col_widths) - 1)))
    total_gt = sum(gt.values())
    totals = [str(sum(counts.values())) for _, counts, _ in configs]
    print(fmt.format("TOTAL", str(total_gt), *totals))


def main():
    print("Loading model...")
    model = YOLO(MODEL_PATH)
    gt = get_ground_truth(model.names)

    print(f"\nGround truth: {dict(gt)} (total={sum(gt.values())})")

    runs = []

    counts, t, n = run_config(model, "OLD (conf=0.25)", 0.25, 0.5, False, True, 800)
    runs.append(("OLD", counts, t / n * 1000))

    counts, t, n = run_config(model, "NEW (conf=0.40, iou=0.45, agnostic_nms)", 0.40, 0.45, True, True, 800)
    runs.append(("NEW+TTA", counts, t / n * 1000))

    counts, t, n = run_config(model, "NEW NO-TTA (faster)", 0.40, 0.45, True, False, 800)
    runs.append(("NEW", counts, t / n * 1000))

    counts, t, n = run_config(model, "NEW CAM (640px, no TTA)", 0.40, 0.45, True, False, 640)
    runs.append(("CAM", counts, t / n * 1000))

    print("\n" + "=" * 70)
    print("INSTANCE COUNT COMPARISON")
    print("=" * 70)
    print_table(gt, runs)

    print("\n" + "=" * 70)
    print("INFERENCE SPEED")
    print("=" * 70)
    for name, _, ms in runs:
        print(f"  {name:<10} {ms:6.1f} ms/image  ({1000/ms:5.1f} FPS)")


if __name__ == '__main__':
    main()
