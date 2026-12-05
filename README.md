# Object detection and evaluation

Two small Python programs demonstrate separate tasks. `webcam.py` shows live YOLO detections and saves the frame you choose. `evaluate.py` runs YOLO on the four labeled COCO8 validation images and checks its predictions using our IoU and matching code.

## Run

From the project folder, use the existing environment.

```bash
.venv/bin/python webcam.py
.venv/bin/python evaluate.py
```

Change the named settings at the top of each script to adjust the camera, model, confidence, IoU, or paths. `yolo11n.pt` and CPU are the defaults.

To follow the code, start with `main()` in the program you ran. The webcam path is `read → predict → draw → display → S saves the displayed PNG`. The evaluation path is `collect or load records → validate → match using IoU → print metrics → save the sweep report`.

## Webcam outputs

Press **S** to save the displayed camera image, including its boxes, labels, and confidence scores, as `captures/<timestamp>.png`. Open the PNG in VS Code or Preview to review it. Press **Q** or close the window to exit.

## Evaluation outputs

The evaluator reads the COCO8 photos and matching `.txt` labels, converts normalized label boxes to pixels, and runs YOLO once per photo. The known COCO class IDs are shared by the dataset and model. Candidate predictions are collected at confidence **0.01** so lower-confidence results remain available for the sweep.

At confidence **0.50** and IoU **0.50**, the verified CPU run produced the following output.

```text
Evaluated 4 images using yolo11n.pt on cpu
Prediction collection cutoff = 0.01
Confidence threshold = 0.50
IoU threshold = 0.50
TP=4, FP=0, FN=13
Precision=1.0000
Recall=0.2353
```

Each run saves `results/coco8-<timestamp>/detections.json`, `confidence_metrics.csv`, and `precision_recall_vs_confidence.png`. The JSON contains 17 reference boxes and, in the verified run, 71 candidate predictions. The CSV has 21 confidence cutoffs from 0.00 to 1.00 with IoU held fixed. Cutoffs below 0.01 use all the saved candidates.

Boxes use `[left, top, right, bottom]` in continuous pixel coordinates. IoU divides shared box area by union area. Matching processes predictions by descending confidence and ascending ID, then chooses the highest-IoU unused reference with the same image and label. Equal-IoU references use ascending ID. Both cutoff comparisons include equality. Precision is `TP / (TP + FP)` and recall is `TP / (TP + FN)`. A zero denominator gives `0.0`.

COCO8's four validation images check the pipeline on a small sample drawn from COCO training data. Labeled images from your intended scene are needed to measure performance there.

## Practice example

In `evaluate.py`, set `INPUT_JSON = ROOT / "data/practice_detections.json"`, then run the same evaluation command. This scores the written example and exports its own report. Restore `INPUT_JSON = None` to collect fresh COCO8 predictions.

| Confidence | IoU | TP | FP | FN | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 0.50 | 2 | 2 | 1 | 0.5000 | 0.6667 |
| 0.40 | 0.50 | 3 | 2 | 0 | 0.6000 | 1.0000 |
| 0.50 | 0.75 | 1 | 3 | 2 | 0.2500 | 0.3333 |

## First setup on another computer

Use Python 3.11 or later. The local project runs with Python 3.12.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p datasets
curl -L https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip -o datasets/coco8.zip
unzip -q datasets/coco8.zip -d datasets
```

The first model run can download `yolo11n.pt`. Camera access requires a local display and camera permission. Each COCO8 image needs a matching label file, including an empty file for an image with no annotated objects.

## Files and tests

- [webcam.py](webcam.py) contains one camera loop that displays detections and handles the S/Q keys.
- [evaluate.py](evaluate.py) contains label loading, prediction collection, validation, IoU, matching, and report export.
- [guide.md](guide.md) explains both programs one step at a time.
- `data/` contains the practice input, and `docs/results/` contains earlier reference outputs.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Eleven focused tests cover geometry, matching, known results, label conversion, report files, saving the displayed image, and camera cleanup. Fresh predictions and all 21 default COCO8 sweep rows were also compared with the earlier implementation and matched exactly.

The earlier `detection_eval/geometry.py`, `evaluator.py`, `cli.py`, and benchmark part of `vision.py` now live in `evaluate.py`. The former window, styling, and capture-report modules have been replaced by `webcam.py`. New webcam captures are PNG files, and evaluation runs use the timestamped result folders described above.
