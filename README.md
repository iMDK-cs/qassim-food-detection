# Qassim Food Detection

A computer vision project for detecting and classifying traditional foods from the Qassim region using YOLOv11. The system locates food items in an image and identifies them, working both on still images and on a live webcam feed.

## What this project does

I built this to explore object detection on a niche dataset: regional Saudi cuisine that doesn't show up in any of the standard pretrained models. The pipeline takes a frame, runs it through a fine-tuned YOLOv11 model, and returns bounding boxes with food labels and confidence scores.

There are three ways to use it:

- Pass a single image, get the detections back with an annotated copy saved
- Point it at a folder, process every image inside
- Open your webcam and have it identify foods in real time as you move things around

The live camera mode runs comfortably above 50 FPS on a decent GPU, which makes the experience feel responsive rather than laggy.

## How it works

The base model is YOLOv11x, the largest variant in the family. I picked the bigger model because the dataset is on the smaller side, and a higher-capacity network generally pulls more out of limited data when paired with strong augmentation.

Training used heavy augmentation. Mosaic, mixup, copy-paste, color jitter, geometric transforms, and vertical flips were all on. The idea is that augmentation effectively multiplies the size of a small dataset by exposing the model to many variations of the same scene. Copy-paste in particular helps when some classes have far fewer instances than others.

After training, I exported the model to ONNX with FP16 precision and used ONNX Runtime with the CUDA execution provider. This gave a noticeable speedup over running raw PyTorch, which made the live camera mode feel much smoother.

The inference settings turned out to matter a lot. After looking at the validation results, I noticed the model was over-predicting for some categories. Raising the confidence threshold, tightening NMS, and turning on agnostic NMS (so duplicate detections across visually similar classes get merged) cleaned this up significantly without retraining.

## Setup

```
pip install -r requirements.txt
```

The trained weights are not in this repo because they exceed GitHub's file size limit. You can find `best.pt` and `best.onnx` attached to the GitHub Releases for this project. Drop them into:

```
runs/detect/runs/qassim/QassimFood_Model_x/weights/
```

If you want to retrain, you'll need a YOLO-format dataset. The training script expects a `data.yaml` that points at your `train/`, `valid/`, and `test/` splits and lists your class names. The original dataset was hosted on Roboflow.

## Usage

Train from scratch:

```
python train.py
```

Run prediction on test images, a single image, or a folder:

```
python predict.py
python predict.py path/to/image.jpg
python predict.py path/to/folder
```

Live webcam detection:

```
python live_camera.py
```

While the camera is running:

- `Q` or `Esc` to quit
- `+` and `-` to adjust the confidence threshold on the fly
- `S` to save a screenshot of the current frame

Export the trained model to ONNX:

```
python export_model.py
```

Run a quick benchmark across different inference settings:

```
python benchmark_inference.py
```

Evaluate on the validation set with a full report:

```
python test_validation.py
```

## Training details

Training was done on a single RTX 3080 with 12 GB of VRAM. The full run took about four hours and stopped early through the patience mechanism after the validation metrics plateaued. The best epoch was reached early in the run, which suggests the model converged quickly and the rest of the training was diminishing returns.

Key settings:

- Optimizer: AdamW with a cosine learning rate schedule
- Image size: 800x800
- Batch size: 8 with gradient accumulation, giving an effective batch of 64
- Mixed precision (AMP) for speed and lower memory use
- Heavy augmentation, with mosaic disabled in the final epochs to let the model fine-tune on cleaner samples

You can see the full training curves in `results/training_curves.png` and the per-epoch metrics in `results/training_metrics.csv`.

## Results

The optimized YOLOv11x model showed a clear improvement over a YOLOv11s baseline I trained earlier. Recall in particular jumped substantially, meaning the model is now catching food items it used to miss. Overall mAP improved by a healthy margin as well.

Inference speed on the RTX 3080:

| Configuration | Speed |
| --- | --- |
| Static image, with TTA | ~21 FPS |
| Static image, no TTA | ~46 FPS |
| Live camera, ONNX FP16 | ~53 FPS |

For real-time use, the ONNX FP16 path is the right one. For batch processing where quality matters more than latency, the TTA path gives a small extra boost.

## What I learned

A few things stood out:

- Augmentation matters far more than I expected when the dataset is small. The right combination probably accounted for most of the gain over the baseline.
- Tuning inference settings (confidence, NMS IoU, agnostic NMS) gave real improvements without spending another minute on training. It's worth treating inference as its own optimization problem.
- Test-time augmentation gives a small but free boost in mAP. Cheap insurance.
- ONNX export with FP16 was the simplest path to production speed. No code changes downstream, just a faster model file.

## Limitations

I want to be honest about where this project stands. The dataset is smaller than what I'd ideally want for a robust food classifier, and certain visually similar items are harder for the model to separate cleanly. With more diverse training data covering different lighting, plating, and camera angles, the model would generalize better to real-world conditions. The trained weights are also fairly large at around 109 MB, which is fine for a desktop or server but would need quantization or a smaller variant before running on a phone or embedded device.

## Repository contents

- `train.py` - training pipeline
- `predict.py` - single image and folder inference
- `live_camera.py` - real-time webcam detection
- `export_model.py` - export the trained model to ONNX
- `benchmark_inference.py` - compare inference settings for speed and accuracy
- `test_validation.py` - full evaluation on the validation set
- `results/` - training curves and per-epoch metrics

## Tech stack

- Python 3.11
- PyTorch 2.6 with CUDA 12.4
- Ultralytics 8.4
- ONNX Runtime GPU
- OpenCV
