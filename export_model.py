from ultralytics import YOLO


def main():
    model_path = 'runs/detect/runs/qassim/QassimFood_Model_x/weights/best.pt'
    model = YOLO(model_path)

    print("Exporting to ONNX (640x640, FP16)...")
    onnx_path = model.export(
        format='onnx',
        imgsz=640,
        half=True,
        simplify=True,
        opset=12,
        dynamic=False,
        device=0,
    )
    print(f"ONNX model saved to: {onnx_path}")


if __name__ == '__main__':
    main()
