from ultralytics import YOLO
import cv2
import sys
from pathlib import Path

MODEL_PATH = 'runs/detect/runs/qassim/QassimFood_Model_x/weights/best.pt'
DEFAULT_SOURCE = 'Data/QassimFood_YOLO_v11.v3i.yolov11/test/images'

CONF_THRESHOLD = 0.40
IOU_THRESHOLD = 0.45
IMG_SIZE = 800

WINDOW_MAX_W = 1280
WINDOW_MAX_H = 720


def fit_window(img):
    h, w = img.shape[:2]
    scale = min(WINDOW_MAX_W / w, WINDOW_MAX_H / h, 1.0)
    if scale < 1.0:
        return cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SOURCE

    if not Path(source).exists():
        print(f"Error: source not found: {source}")
        return

    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    class_names = model.names

    print(f"Running detection on: {source}")
    print(f"Settings: conf={CONF_THRESHOLD}, iou={IOU_THRESHOLD}, imgsz={IMG_SIZE}, agnostic_nms=True\n")

    results = model.predict(
        source=source,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=IMG_SIZE,
        agnostic_nms=True,
        augment=True,
        device=0,
        verbose=False,
        save=True,
        project='runs/detect/runs/qassim',
        name='QassimFood_predict_output',
        exist_ok=True,
    )

    for i, r in enumerate(results):
        img_name = Path(r.path).name
        annotated = r.plot()

        print(f"[{i+1}/{len(results)}] {img_name}")
        if len(r.boxes) == 0:
            print("    No food detected")
        else:
            for box in r.boxes:
                label = class_names[int(box.cls)]
                conf = float(box.conf)
                print(f"    {label:<10}  {conf:.1%}")
        print()

        display = fit_window(annotated)
        cv2.imshow("Qassim Food Detection - Press any key for next image | ESC to exit", display)
        key = cv2.waitKey(0) & 0xFF
        if key == 27:
            break

    cv2.destroyAllWindows()
    print(f"Annotated images saved to: runs/detect/runs/qassim/QassimFood_predict_output/")


if __name__ == '__main__':
    main()
