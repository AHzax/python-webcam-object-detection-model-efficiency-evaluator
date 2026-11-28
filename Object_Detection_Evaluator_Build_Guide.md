# Object Detection Evaluator Build Guide

## Build instructions

Inspect the repository and its project instructions before making changes. Use the layout below for a new project. Implement and verify the complete project in one build, following the five phases below.

## What the project does

Build a Python tool for object detection and evaluation with these entry points.

| Entry point | Input | Output |
| --- | --- | --- |
| JSON evaluator | Reference boxes and scored predictions | TP, FP, FN, precision, recall, and a confidence sweep |
| Webcam | Live camera frames and pretrained YOLO | On-screen boxes, labels, and confidence scores, with optional saved stills |
| Labeled-image benchmark | Images and their matching annotations | YOLO predictions, evaluator results, and the confidence sweep |

Use Python 3.11 or later, the standard library for reading data and tests, NumPy for threshold generation, and Matplotlib for the chart. The synthetic fixture below verifies the geometric calculation and one-to-one matching.

## Suggested repository layout

| Path | Responsibility |
| --- | --- |
| `detection_eval/__init__.py` | Python package marker |
| `detection_eval/geometry.py` | Box validation and Intersection over Union |
| `detection_eval/evaluator.py` | Prediction filtering, matching, and metric calculations |
| `detection_eval/cli.py` | JSON loading, command-line options, and shared report export |
| `detection_eval/vision.py` | Webcam preview, label import, and labeled-image benchmarking |
| `data/practice_detections.json` | Synthetic reference boxes and predictions from this guide |
| `tests/test_evaluator.py` | Small tests for geometry, matching, and aggregate results |
| `tests/test_vision.py` | Label conversion and benchmark export tests |
| `requirements.txt` | NumPy and Matplotlib for the JSON evaluator |
| `requirements-vision.txt` | Base requirements plus Ultralytics, OpenCV, and PyYAML |
| `README.md` | Setup, input format, commands, tested example, and limitations |
| `.gitignore` | Local environments, caches, generated results, datasets, model weights, and captures |

Use short functions with descriptive names and small type hints. Keep geometry and matching callable from tests without running the command line or opening a plot. List the main Python modules in the README.

## Data contract

The JSON object has two arrays called `ground_truth` and `predictions`. Both may be empty. Every record has a string `id`, `image`, and `label` plus a four-number `box`. Predictions also have a numeric `confidence` from 0 to 1. IDs are unique within each array. Image IDs and labels match exactly.

A box is `[x_min, y_min, x_max, y_max]` in continuous coordinates. Its width is `x_max − x_min` and its height is `y_max − y_min`. Require finite coordinates, positive width and height, and finite confidence. Reject malformed input with an error that identifies the record or field. Keep the same coordinate convention throughout.

Save this synthetic fixture as `data/practice_detections.json`.

```json
{
  "ground_truth": [
    {"id": "g1", "image": "frame-001", "label": "person", "box": [0, 0, 10, 10]},
    {"id": "g2", "image": "frame-001", "label": "bag", "box": [20, 0, 30, 10]},
    {"id": "g3", "image": "frame-002", "label": "person", "box": [5, 5, 15, 15]}
  ],
  "predictions": [
    {"id": "p1", "image": "frame-001", "label": "person", "confidence": 0.95, "box": [0, 0, 10, 10]},
    {"id": "p2", "image": "frame-001", "label": "person", "confidence": 0.85, "box": [1, 1, 9, 9]},
    {"id": "p3", "image": "frame-001", "label": "bag", "confidence": 0.7, "box": [22, 0, 32, 10]},
    {"id": "p5", "image": "frame-002", "label": "bag", "confidence": 0.6, "box": [5, 5, 15, 15]},
    {"id": "p4", "image": "frame-002", "label": "person", "confidence": 0.45, "box": [5, 5, 15, 15]}
  ]
}
```

## Phase 1. Implement Intersection over Union

Implement `intersection_over_union(box_a, box_b)`. It returns the shared area divided by the union area. The intersection rectangle uses the larger left/top coordinates and the smaller right/bottom coordinates. Clamp either negative intersection dimension to zero. The union equals the sum of both box areas minus their intersection.

| Box A | Box B | Expected |
| --- | --- | --- |
| `[0, 0, 4, 4]` | `[0, 0, 4, 4]` | `1.0` |
| `[0, 0, 4, 4]` | `[4, 0, 8, 4]` | `0.0` for a shared edge |
| `[0, 0, 4, 4]` | `[2, 2, 6, 6]` | `1/7` |
| `[0, 0, 4, 4]` | `[1, 1, 3, 3]` | `0.25` |
| `[1, 0, 1, 4]` | `[0, 0, 4, 4]` | Clear invalid-box error |

Check that swapping A and B keeps the score the same. Compare fractional results with a tolerance. The partial overlap case has intersection area 4 and union area 28.

## Phase 2. Implement one-to-one matching

1. Keep predictions with confidence at or above the chosen cutoff. Sort by descending confidence, with ascending prediction ID as the tie-breaker.
2. For each retained prediction, consider unmatched reference boxes from the same image and class. Compare their IoUs and pick the highest. Break equal-IoU ties by ascending reference ID.
3. A best IoU at or above the cutoff counts as one true positive. Mark that reference used. A retained prediction without a qualifying match counts as one false positive.
4. After all retained predictions have been examined, every unmatched reference counts as one false negative. Results cover all images and classes together.
5. Compute precision as `TP / (TP + FP)` and recall as `TP / (TP + FN)`. For this project, report `0.0` when a denominator is zero and document that convention. Keep full numerical precision internally.

Support confidence cutoffs from 0 to 1 inclusive and IoU cutoffs above 0 up to 1. Keep used-reference state local to one evaluation call so later runs on the same inputs start fresh. A simple index by image and class keeps the matching logic easy to follow and skips irrelevant candidates.

### Results to reproduce

| Confidence cutoff | IoU cutoff | TP | FP | FN | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 0.50 | 2 | 2 | 1 | 0.5000 | 0.6667 |
| 0.40 | 0.50 | 3 | 2 | 0 | 0.6000 | 1.0000 |
| 0.50 | 0.75 | 1 | 3 | 2 | 0.2500 | 0.3333 |

At 0.50 confidence and 0.50 IoU, `p1` matches `g1` and `p3` matches `g2`. `p2` duplicates an already matched object. `p5` has the wrong class even though its geometry matches `g3`. `p4` falls below the confidence cutoff, so `g3` stays unmatched.

Check the following additional cases during review.

- A prediction in another frame stays unmatched even if the box and class are identical.
- A duplicate never counts as an extra true positive.
- A prediction exactly at the confidence cutoff and a match exactly at the IoU cutoff qualify.
- Empty predictions and three reference boxes give `TP=0, FP=0, FN=3`. Empty references make every retained prediction a false positive.
- The same data in a different input order gives the same result with the documented tie-breakers.
- Calling the evaluator twice on the same objects produces the same counts and leaves the input data intact.

## Phase 3. Add the CLI and confidence sweep

Use `argparse` and a positional input path. The single-run mode accepts `--confidence-threshold` and `--iou-threshold`, both defaulting to 0.50. The sweep mode accepts `--sweep`, `--iou-threshold`, and `--output-dir`, which defaults to `results`. Treat the single confidence flag and sweep flag as mutually exclusive. A bad input file or invalid threshold should produce a clear message and a nonzero exit.

Single run.

```bash
python -m detection_eval.cli data/practice_detections.json \
  --confidence-threshold 0.50 --iou-threshold 0.50
```

Print both cutoffs, the three counts, and precision and recall. For the command above, the expected values are `TP=2, FP=2, FN=1`, precision `0.5000`, and recall `0.6667` to four decimal places.

Sweep.

```bash
python -m detection_eval.cli data/practice_detections.json \
  --sweep --iou-threshold 0.50 --output-dir results
```

Use NumPy to generate 21 confidence cutoffs from 0.00 through 1.00 in increments of 0.05. Round the generated cutoffs to two decimal places before comparing them with scores so boundary values behave predictably. Keep IoU fixed for each sweep.

- `results/confidence_metrics.csv` should contain one row per cutoff with `confidence_threshold, iou_threshold, tp, fp, fn, precision, recall`.
- `results/precision_recall_vs_confidence.png` should show confidence on the horizontal axis, precision and recall on the vertical axis, and a legend. Set the metric axis to 0–1. Save it without needing a display window.

## Phase 4. Add webcam detection and a labeled-image benchmark

Install the optional vision dependencies. Use `requirements-vision.txt` to include `-r requirements.txt`, `ultralytics`, `opencv-python`, and `PyYAML`. Use the pretrained `yolo11n.pt` detector and CPU by default. Accept a local model file or a different device through command-line options. The first run may download the model weights. [YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11)

```bash
python -m pip install -r requirements-vision.txt
```

### Live webcam

Provide `python -m detection_eval.vision webcam` with `--camera`, `--model`, `--device`, `--confidence-threshold`, and `--capture-dir`. Default to camera `0` and a display cutoff of `0.25`.

```bash
python -m detection_eval.vision webcam \
  --camera 0 --model yolo11n.pt --device cpu --capture-dir captures
```

Open the camera with OpenCV and load the model once. For each frame, run detection and show the predicted boxes, class names, and confidence scores in a preview window. Press `q` to exit. When a capture folder is set, press `s` to save the original frame as a uniquely named PNG for later labeling. Release the camera and close the preview on exit. If camera access fails, report the selected device index and the error. [OpenCV camera capture](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html) · [YOLO prediction results](https://docs.ultralytics.com/modes/predict)

### Benchmark on labeled images

Use the **four COCO8 validation images** as a quick check of the complete pipeline. Download the official images and labels archive. Extract it so `datasets/coco8/images/val` and `datasets/coco8/labels/val` exist. Save the official class map as `datasets/coco8.yaml`. The same benchmark accepts a folder of webcam stills and their matching YOLO label files. [COCO8 dataset guide](https://docs.ultralytics.com/datasets/detect/coco8) · [Download images and labels](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip) · [Official class map](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco8.yaml)

```bash
python -m detection_eval.vision benchmark \
  --images datasets/coco8/images/val \
  --labels datasets/coco8/labels/val \
  --names datasets/coco8.yaml \
  --model yolo11n.pt --device cpu \
  --output-dir results/coco8
```

1. Use each image’s relative path as its image ID. Load the matching `.txt` annotation from the labels folder. An empty label file represents an image with zero annotated objects. Report missing or malformed files with their path.
2. Read the annotation’s class ID and normalized center coordinates, width, and height. Map the class ID through the dataset’s `names` and convert the box to `[x_min, y_min, x_max, y_max]` in original-image pixels. For example, a 200 × 100 image with normalized center `[0.5, 0.5]` and size `[0.4, 0.2]` gives `[60, 40, 140, 60]`. [YOLO annotation format](https://docs.ultralytics.com/datasets/detect)
3. Run YOLO on those exact images. Use `result.boxes.xyxy`, `result.boxes.cls`, and `result.boxes.conf` to export predicted boxes, class IDs, and confidence scores. Map predictions through the model’s class names. Check the dataset class names against the model’s names so both lists use the same labels. [Prediction result fields](https://docs.ultralytics.com/modes/predict)
4. Save `detections.json` in the output folder using the existing `ground_truth` and `predictions` format. Use a prediction collection cutoff of `0.01`. The sweep evaluates the saved candidates, so a cutoff below `0.01` uses all saved predictions. Record the model, dataset, evaluated image count, and collection cutoff with the run.
5. Reuse the existing evaluation and sweep logic. Print TP, FP, FN, precision, and recall at defaults of `0.50` confidence and `0.50` IoU, with CLI options to change both. Save `confidence_metrics.csv` and `precision_recall_vs_confidence.png` in the same folder.

Webcam predictions appear immediately. Accuracy on your own room requires labels drawn on the exact webcam stills being scored. Save the stills, annotate each in the model’s class vocabulary, and use those files with the benchmark. Describe COCO8 results as pipeline verification because it has four validation images drawn from COCO training data. Use a larger set of labeled frames from the intended scene to select an operating cutoff.

## Phase 5. Verify and document

On macOS or Linux, run these commands from the project folder once the requirements file and tests exist.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Use the tests to check all three expected result rows. Run both CLI examples. Verify the single-run totals and confirm that the sweep CSV has 21 rows of results plus its heading. Open the chart. Check that a deliberately invalid box produces the expected clear error. For each failing check, report the command, error, and cause if identified.

Test the normalized-label conversion, an empty label file, a missing label file, and correct image IDs in the benchmark export. Use test detections for these checks. Run the COCO8 benchmark with the real model and confirm that it produces valid JSON, a CSV with 21 result rows, and the chart. On a machine with camera access, verify the live overlay, the save key, and clean exit.

Write a short README with setup steps for both dependency files, the input schema, test and run commands, and actual output from a verified run. Explain what the confidence and IoU cutoffs control, what the public dataset checks, and how to benchmark saved webcam stills.

## Publish to GitHub

The commands below apply to a new local project and an empty GitHub repository named `object-detection-evaluator`. For an existing project, use its current branch and remote and run the applicable commit and push steps.

```bash
git init -b main
git status --short
git add detection_eval data/practice_detections.json tests README.md requirements.txt requirements-vision.txt .gitignore
git diff --cached --stat
git commit -m "Build object detection evaluator"
git remote add origin https://github.com/YOUR_USERNAME/object-detection-evaluator.git
git push -u origin HEAD
```

Replace `YOUR_USERNAME` with the GitHub account or organisation name. Review the staged files before committing. After pushing, verify that GitHub shows the README, Python modules, tests, and synthetic fixture.
