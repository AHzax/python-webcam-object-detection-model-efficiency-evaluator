# Object Detection Evaluator

https://github.com/AHzax/python-webcam-object-detection-model-efficiency-evaluator

## How to run

Open a terminal in the project folder and run this command after completing the setup instructions below.

```bash
.venv/bin/python -m detection_eval.vision webcam
```

Click **Save & process** to capture a photo and show its chart. Press **q** to close the app. For a new computer, follow the setup instructions below first.

## About the project

This project detects objects through your webcam, saves photos, and shows charts. It can also compare detections with manually labeled images to measure how well the detector performs.

## Using the app

The camera opens with controls floating over the image.

| What you want to do | What to press |
| --- | --- |
| Save a photo and show its chart | **Save & process**, or **s** |
| Look at a saved photo | Its thumbnail on the left |
| Go back to the camera | **Return to live**, or **Escape** |
| See the labeled-image benchmark chart | **Benchmark** |
| Close the app | The window's close button, or **q** |

After saving, your photo appears in the left gallery and its chart appears in the same window. The chart shows the model's confidence scores. To measure correct detections and missed objects, the photo needs reference labels showing the actual objects.

Your original photos are saved in `captures/`. Each photo's processed image, predictions, and chart are saved in `captures/reports/<photo-name>/`.

## Example results

The webcam workspace shows live detections, saved captures, and a confidence chart in the same window.

![Webcam workspace with capture gallery, Save button, and confidence chart](docs/results/webcam-workspace.png)

The labeled COCO8 benchmark evaluates four validation images containing 17 reference objects. At confidence 0.50 and IoU 0.50, this run produced TP=4, FP=0, FN=13, precision 1.0000, and recall 0.2353. The chart shows the results across 21 confidence cutoffs.

![Precision and recall across confidence cutoffs on COCO8](docs/results/coco8-confidence-chart.png)

Download the [COCO8 metrics CSV](docs/results/coco8-confidence-metrics.csv), [COCO8 detections JSON](docs/results/coco8-detections.json), [practice metrics CSV](docs/results/practice-confidence-metrics.csv), or [practice chart](docs/results/practice-confidence-chart.png).

## Understand the results

| Term | Meaning |
| --- | --- |
| Confidence | The score the model gives a prediction |
| TP, or true positive | A prediction that correctly matches a labeled object |
| FP, or false positive | A prediction that has no matching labeled object |
| FN, or false negative | A labeled object the detector missed |
| Precision | The share of retained predictions that correctly match labeled objects |
| Recall | The share of labeled objects the detector found |
| IoU | How much the predicted box overlaps the reference box, relative to their combined area |

For example, `TP=2, FP=2, FN=1` means two correct detections, two false detections, and one missed object.

## Setup

Use these steps for a fresh setup. Run commands from the project folder. Check that `python3 --version` is 3.11 or later before creating a new environment. The local `.venv` was created with Python 3.12 on Apple Silicon.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For webcam detection and image benchmarking, install the optional vision dependencies.

```bash
python -m pip install -r requirements-vision.txt
```

The webcam window uses Tkinter and Pillow. Check that your Python includes Tkinter with `python -c "import tkinter"`.

If `.venv` already exists on this Mac, start with `source .venv/bin/activate`. Recreate it when moving between computers. The vision requirements include compatibility pins for Intel macOS. CPU is the default device. An alternative such as `--device mps` can be selected when supported by the installed PyTorch build.

## Input format and matching

`ground_truth` contains the reference boxes for the actual objects. `predictions` contains the boxes produced by the model. These are stored as two lists in a JSON file, and either list can be empty.

Each record has text fields `id`, `image`, and `label`, plus `box` containing `[x_min, y_min, x_max, y_max]`. Predictions also have a numeric `confidence` between 0 and 1. IDs must be unique within each list. Coordinates must be finite and describe positive width and height. Booleans are rejected as numeric values.

```json
{
  "ground_truth": [
    {"id": "g1", "image": "frame.png", "label": "person", "box": [0, 0, 10, 10]}
  ],
  "predictions": [
    {"id": "p1", "image": "frame.png", "label": "person", "box": [0, 0, 10, 10], "confidence": 0.95}
  ]
}
```

Coordinates are continuous. A box from 0 to 10 has width 10. Intersection over Union (IoU) measures the shared area divided by the union area. Touching edges have zero intersection.

The confidence cutoff keeps predictions with scores at or above it. Predictions are processed by descending confidence, then ascending prediction ID. Each prediction selects the unmatched reference with highest IoU in the same image and class. Equal IoUs use ascending reference ID. A match qualifies at or above the IoU cutoff. Each reference can be matched once. Unmatched retained predictions are false positives, and unmatched references are false negatives.

Precision is `TP / (TP + FP)` and recall is `TP / (TP + FN)`. A zero denominator produces `0.0`. Calculations keep full precision, with four decimal places printed for metrics. Image IDs and class labels must match exactly.

## Evaluate JSON

```bash
python -m detection_eval.cli data/practice_detections.json \
  --confidence-threshold 0.50 --iou-threshold 0.50
```

Verified output from the bundled practice fixture follows.

```text
Confidence threshold = 0.50
IoU threshold = 0.50
TP=2, FP=2, FN=1
Precision=0.5000
Recall=0.6667
```

The tests also verify the other two guide examples.

| Confidence | IoU | TP | FP | FN | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| 0.40 | 0.50 | 3 | 2 | 0 | 0.6000 | 1.0000 |
| 0.50 | 0.75 | 1 | 3 | 2 | 0.2500 | 0.3333 |

```bash
python -m detection_eval.cli data/practice_detections.json \
  --sweep --iou-threshold 0.50 --output-dir results
```

The sweep saves `confidence_metrics.csv` with 21 result rows and `precision_recall_vs_confidence.png`. Confidence ranges from 0.00 to 1.00 in steps of 0.05, rounded before comparison. The chart is rendered without a display window. Use either `--sweep` or `--confidence-threshold` in a command.

## Webcam

```bash
python -m detection_eval.vision webcam \
  --camera 0 --model yolo11n.pt --device cpu --capture-dir captures
```

The camera fills the window, with dark frosted-glass controls and a blue-purple **Save & process** button floating over it. A scrollable capture gallery appears on the left and a chart appears in a compact overlay. Live detection shows boxes, class names, and scores at a default confidence cutoff of 0.25. Camera and model work runs in a worker thread so the controls remain responsive.

Click **Save & process**, or press **s**, to save the exact displayed original frame as a uniquely named PNG. It appears in the gallery and is processed into an annotated image, saved predictions, and a confidence chart in the same window. The live camera continues after processing. Click a thumbnail to review that capture. **Return to live**, or **Escape**, resumes the camera view. Press **q** or close the window to release the camera and exit. Save is available while viewing the live camera. The capture folder defaults to `captures`.

Capture reports are saved in `captures/reports/<capture-name>/` as `annotated.jpg`, `predictions.json`, and `chart.png`. A confidence chart shows model scores for the selected image. To calculate precision and recall, supply matching YOLO reference labels with `--labels-dir labels`. An empty label file represents zero annotated objects. A missing file keeps confidence analysis available. A labeled capture also exports `confidence_metrics.csv`.

```bash
python -m detection_eval.vision webcam --capture-dir captures --labels-dir labels
```

The **Benchmark** button shows the existing labeled-image evaluation chart in the window. Its source and evaluated image count are shown with it. Reports default to `results/coco8`. Select another saved benchmark using `--report-dir path/to/report`.

macOS may request camera permission for the application running Python. Model weights may download on first use. Select a local model with `--model path/to/model.pt`.

## Benchmark labeled images

The bundled COCO8 validation split has four images and matching YOLO labels. To obtain the dataset on another machine, use the official archive and class map.

```bash
mkdir -p datasets
curl -L https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip -o datasets/coco8.zip
unzip -o datasets/coco8.zip -d datasets
curl -L https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/coco8.yaml -o datasets/coco8.yaml
python -m detection_eval.vision benchmark \
  --images datasets/coco8/images/val \
  --labels datasets/coco8/labels/val \
  --names datasets/coco8.yaml \
  --model yolo11n.pt --device cpu --output-dir results/coco8
```

Each label file uses rows of `class_id center_x center_y width height` in normalized coordinates. A 200 × 100 image with `0 0.5 0.5 0.4 0.2` gives a person box `[60, 40, 140, 60]` when class 0 is person. An empty label file represents zero annotated objects. Every image needs a matching `.txt` file, including images with zero objects. Nested folders retain relative image IDs and matching label paths. The YAML `names` map must agree with the model's class names.

The benchmark saves `detections.json`, `confidence_metrics.csv`, and `precision_recall_vs_confidence.png`. Run metadata records the model, dataset, image count, and collection cutoff. Candidate predictions are collected at confidence 0.01, so sweep cutoffs below 0.01 use all saved candidates. Evaluation defaults to confidence 0.50 and IoU 0.50. Change either with `--confidence-threshold` or `--iou-threshold`.

The real CPU benchmark was verified on 28 November 2026 with Python 3.12.16, Ultralytics 8.4.220, and PyTorch 2.15.0 on Apple Silicon. It exported 17 reference boxes and 71 candidate predictions. Both sweep CSVs contain 21 result rows, and both charts were opened for inspection. The benchmark printed these results.

```text
Evaluated 4 images using yolo11n.pt on cpu
Prediction collection cutoff = 0.01
Confidence threshold = 0.50
IoU threshold = 0.50
TP=4, FP=0, FN=13
Precision=1.0000
Recall=0.2353
Saved detections and confidence sweep to results/coco8
```

COCO8 verifies the pipeline using four validation images drawn from COCO training data. Measure accuracy for your own scene using labeled frames from that scene. Detection postprocessing and the collection cutoff limit the candidates available to this evaluator. The reported metrics aggregate images and classes using the matching rule above. [Ultralytics COCO8 documentation](https://docs.ultralytics.com/datasets/detect/coco8)

To benchmark webcam stills, save original frames, annotate those exact images using the model's class vocabulary, and place matching YOLO `.txt` files in a labels folder. Then run the benchmark with `--images captures --labels labels --names datasets/coco8.yaml`. Use a larger set of representative labeled frames to choose a confidence cutoff.

## Verification and modules

```bash
python -m unittest discover -s tests -v
```

All 70 tests passed on this Mac. Tests cover geometry, one-to-one matching, all three practice result rows, validation errors, CLI exports, label conversion, capture processing, benchmark exports with test detections, report recovery after failed writes, UI click routing, full-camera rendering, and webcam cleanup with simulated camera input. `python -m pip check` passed. An invalid zero-width box exited with a clear record-specific error.

A real camera integration check exercised the workspace's Save button, new thumbnail, in-window chart, capture review, Return to live, Benchmark button, and clean camera release. A rendered image from that run is saved as `results/webcam-ui-preview.png`. The earlier keyboard-preview check's original capture is in `results/webcam_check/`.

| Module | Responsibility |
| --- | --- |
| `geometry.py` | Box validation and IoU |
| `evaluator.py` | Detection validation, matching, counts, and metrics |
| `cli.py` | JSON entry point, confidence sweep, CSV, and chart |
| `vision.py` | Label import, webcam preview, and labeled-image benchmark |
| `webcam_ui.py` | Full-camera desktop workspace, gallery, controls, and camera worker |
| `webcam_style.py` | Frosted-glass overlays, gradient controls, and hit regions |
| `capture_reports.py` | Saved-frame predictions, annotated images, and confidence or accuracy charts |

Generated reports, datasets, weights, captures, and local environments are ignored by Git. Keep the dataset and model download steps available when sharing the source.
