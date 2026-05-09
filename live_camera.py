from ultralytics import YOLO
import cv2
import time
import sys

MODEL_PATH = 'runs/detect/runs/qassim/QassimFood_Model_x/weights/best.pt'
ONNX_PATH = 'runs/detect/runs/qassim/QassimFood_Model_x/weights/best.onnx'

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

CONF_THRESHOLD = 0.40
IOU_THRESHOLD = 0.45
IMG_SIZE = 640

COLOR_PALETTE = [
    (0, 255, 0),
    (255, 128, 0),
    (0, 200, 255),
    (200, 0, 255),
    (255, 255, 0),
    (0, 128, 255),
    (255, 0, 128),
    (128, 255, 0),
]


def color_for(class_id):
    return COLOR_PALETTE[class_id % len(COLOR_PALETTE)]


def load_model():
    from pathlib import Path
    if Path(ONNX_PATH).exists():
        print(f"Loading ONNX model (faster): {ONNX_PATH}")
        return YOLO(ONNX_PATH, task='detect')
    print(f"Loading PyTorch model: {MODEL_PATH}")
    return YOLO(MODEL_PATH)


def draw_detection(frame, x1, y1, x2, y2, label, conf, class_id):
    color = color_for(class_id)
    thickness = 3

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    text = f"{label} {conf:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    font_thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)

    label_y = max(y1, th + 10)
    cv2.rectangle(frame, (x1, label_y - th - 10), (x1 + tw + 8, label_y + 4), color, -1)
    cv2.putText(frame, text, (x1 + 4, label_y - 5), font, font_scale, (0, 0, 0), font_thickness)


def draw_hud(frame, fps, detection_count, conf_threshold):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    info = f"FPS: {fps:5.1f}   Detections: {detection_count}   Conf: {conf_threshold:.2f}"
    cv2.putText(frame, info, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    hint = "[Q]uit  [+/-] confidence  [S]creenshot"
    (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(frame, hint, (frame.shape[1] - tw - 10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)


def open_camera(preferred_index):
    backends = [
        ('DSHOW', cv2.CAP_DSHOW),
        ('ANY', cv2.CAP_ANY),
        ('MSMF', cv2.CAP_MSMF),
    ]
    indices_to_try = [preferred_index] + [i for i in range(4) if i != preferred_index]

    for idx in indices_to_try:
        for backend_name, backend_id in backends:
            cap = cv2.VideoCapture(idx, backend_id)
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                print(f"Camera opened: index={idx}, backend={backend_name}, size={frame.shape[1]}x{frame.shape[0]}")
                return cap
            cap.release()
    return None


def main():
    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 else CAMERA_INDEX

    model = load_model()
    class_names = model.names

    cap = open_camera(cam_index)
    if cap is None:
        print("Error: cannot open any camera. Check that:")
        print("  - A camera is connected")
        print("  - No other app (Zoom, Teams, etc.) is using it")
        print("  - Windows Camera privacy settings allow desktop apps")
        return

    print("\nCamera started. Point the camera at food.")
    print("Controls:  Q = quit  |  + / - = adjust confidence  |  S = save screenshot\n")

    conf_threshold = CONF_THRESHOLD
    fps_smooth = 0.0
    screenshot_count = 0
    window_name = "Food Detection - Live Camera"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, FRAME_WIDTH, FRAME_HEIGHT)

    consecutive_failures = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            consecutive_failures += 1
            if consecutive_failures > 30:
                print("Error: too many failed frames")
                break
            continue
        consecutive_failures = 0

        t0 = time.time()
        results = model.predict(
            source=frame,
            conf=conf_threshold,
            iou=IOU_THRESHOLD,
            imgsz=IMG_SIZE,
            agnostic_nms=True,
            device=0,
            verbose=False,
        )
        infer_time = time.time() - t0

        r = results[0]
        detection_count = 0

        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            cls_ids = r.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), conf, cls_id in zip(boxes, confs, cls_ids):
                draw_detection(frame, x1, y1, x2, y2, class_names[cls_id], float(conf), int(cls_id))
                detection_count += 1

        instant_fps = 1.0 / max(infer_time, 1e-6)
        fps_smooth = fps_smooth * 0.9 + instant_fps * 0.1

        draw_hud(frame, fps_smooth, detection_count, conf_threshold)

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key == ord('+') or key == ord('='):
            conf_threshold = min(0.95, conf_threshold + 0.05)
            print(f"Confidence threshold: {conf_threshold:.2f}")
        elif key == ord('-') or key == ord('_'):
            conf_threshold = max(0.05, conf_threshold - 0.05)
            print(f"Confidence threshold: {conf_threshold:.2f}")
        elif key == ord('s'):
            screenshot_count += 1
            filename = f"screenshot_{screenshot_count:03d}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Screenshot saved: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print("Camera closed.")


if __name__ == '__main__':
    main()
