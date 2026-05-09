from ultralytics import YOLO
import os


def main():
    data_path = 'Data/QassimFood_YOLO_v11.v3i.yolov11/data.yaml'

    print(f"Current working directory: {os.getcwd()}")
    if not os.path.exists(data_path):
        print(f"Error: dataset file not found at {data_path}")
        if os.path.exists('Data'):
            print(f"Contents of Data directory: {os.listdir('Data')}")
        return

    model = YOLO('yolo11x.pt')

    model.train(
        data=data_path,

        epochs=300,
        imgsz=800,
        device=0,
        batch=8,
        nbs=64,
        workers=8,
        amp=True,
        cache='ram',

        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=5.0,
        warmup_momentum=0.8,
        weight_decay=0.0005,

        patience=50,

        mosaic=1.0,
        close_mosaic=15,
        mixup=0.2,
        copy_paste=0.3,

        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.5,

        degrees=15.0,
        translate=0.15,
        scale=0.6,
        perspective=0.0005,
        flipud=0.5,
        fliplr=0.5,

        dropout=0.1,

        box=7.5,
        cls=0.7,
        dfl=1.5,

        name='QassimFood_Model_x',
        project='runs/qassim',
        exist_ok=True,
        seed=42,
        save=True,
        save_period=25,
        plots=True,
        deterministic=True,
    )

    print("\nRunning final validation with Test-Time Augmentation (TTA)...")
    metrics = model.val(
        data=data_path,
        imgsz=800,
        augment=True,
        conf=0.001,
        iou=0.6,
        device=0,
        plots=True,
        split='val',
    )
    print(f"\nmAP50 (with TTA) = {metrics.box.map50:.4f}")
    print(f"mAP50-95 (with TTA) = {metrics.box.map:.4f}")
    print(f"Precision = {metrics.box.mp:.4f} | Recall = {metrics.box.mr:.4f}")


if __name__ == '__main__':
    main()
