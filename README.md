# Object detection and evaluation

Two small Python programs demonstrate separate tasks. `webcam.py` shows live YOLO detections and saves the frame you choose. `evaluate.py` runs YOLO on three selected COCO8 validation images and checks its predictions using our IoU and matching code.

## Run

From the project folder, use the existing environment.

```bash
.venv/bin/python webcam.py
.venv/bin/python evaluate.py
.venv/bin/python evaluate.py practice
```

Change the named settings at the top of each script to adjust the camera, model, confidence, IoU, or paths. `yolo11n.pt` and CPU are the defaults.

To follow the code, start with `main()` in the program you ran. The webcam path is `read → predict → draw → display → S saves the displayed PNG`. The evaluation path is `collect or load records → match using IoU → print metrics → save detections.json`.

## Webcam outputs

Press **S** to save the displayed camera image, including its boxes, labels, and confidence scores, as `captures/<timestamp>.png`. Open the PNG in VS Code or Preview to review it. Press **Q** or close the window to exit.

## Evaluation outputs

The evaluator reads the COCO8 photos and matching `.txt` labels, converts normalized label boxes to pixels, and runs YOLO once per photo. The known COCO class IDs are shared by the dataset and model. YOLO uses the same confidence setting as evaluation, **0.50** by default.

Each nonempty label line describes one object. Its first number is a class ID, such as `0` for person, `16` for dog, or `20` for elephant. The script gets class names from the model's `detector.names` mapping. The three selected photos contain eight labeled objects altogether.

At confidence **0.50** and IoU **0.50**, the verified CPU run produced the following output.

```text
Evaluated 3 images using yolo11n.pt on cpu
Confidence threshold = 0.50
IoU threshold = 0.50
TP=3, FP=0, FN=5
Precision=1.0000
Recall=0.3750
```

Each run saves one file, `results/coco8-<timestamp>/detections.json`, containing both human answers and YOLO predictions. The verified run contains eight reference boxes and three predictions. Scores are printed in the terminal. Change `CONFIDENCE_THRESHOLD` or `IOU_THRESHOLD` at the top of `evaluate.py` and rerun to try another setting.

Boxes use `[left, top, right, bottom]` in continuous pixel coordinates. IoU divides shared box area by union area. Matching processes predictions by descending confidence and ascending ID, then chooses the highest-IoU unused reference with the same image and label. Equal-IoU references use ascending ID. Both cutoff comparisons include equality. Precision is `TP / (TP + FP)` and recall is `TP / (TP + FN)`. A zero denominator gives `0.0`.

The examples expect correctly formed ground-truth and prediction records with unique IDs and positive box dimensions. Confidence settings range from `0` to `1`, and IoU thresholds are above `0` and at most `1`.

The three-photo example uses `000000000036.jpg` (two objects), `000000000042.jpg` (one object), and `000000000061.jpg` (five objects). The busier `000000000049.jpg` and its matching label file were removed from this example. COCO8 is drawn from COCO training data. Labeled images from your intended scene are needed to measure performance there.

## Practice example

Run `.venv/bin/python evaluate.py practice`. This reads the written ground truth and predictions from `data/practice_detections.json`, then uses the same IoU and evaluation functions as COCO8. It prints the scores and copies the input records into `results/practice-<timestamp>/detections.json`. The command selects the example, so changing between examples requires no code edits.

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
rm -r datasets/coco8/images/train datasets/coco8/labels/train
rm datasets/coco8/images/val/000000000049.jpg datasets/coco8/labels/val/000000000049.txt
```

The first model run can download `yolo11n.pt`. Camera access requires a local display and camera permission. Each COCO8 image needs a matching label file, including an empty file for an image with no annotated objects.

## Files and tests

- [webcam.py](webcam.py) contains one camera loop that displays detections and handles the S/Q keys.
- [evaluate.py](evaluate.py) contains label loading, prediction collection, IoU, matching, and saving the JSON.
- [guide.md](guide.md) explains both programs one step at a time.
- `data/` contains the practice input, and `docs/results/coco8-detections.json` is the saved three-photo reference used by the tests.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Ten focused tests cover geometry, matching, known results, label conversion, the practice command and saved JSON, saving the displayed image, and camera cleanup.
