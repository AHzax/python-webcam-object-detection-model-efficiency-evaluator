# Learn the two programs

Follow each step in order. Read its function path, predict what will happen, run the experiment, and explain the result in your own words. The settings live at the top of the scripts.

| File or folder | Contribution |
| --- | --- |
| [webcam.py](webcam.py) | Live detection and saving the exact displayed result. |
| [evaluate.py](evaluate.py) | Fresh COCO8 predictions, IoU matching, metrics, CSV, and chart. |
| [data/practice_detections.json](data/practice_detections.json) | Three reference objects and five example predictions with known answers. |
| `yolo11n.pt`, `datasets/coco8/` | Model weights and the labeled validation photos. |
| `captures/`, `results/` | Timestamped outputs from the two programs. |
| [requirements.txt](requirements.txt), [tests/](tests/) | Required packages and checks of expected results. |

## Step 1. Open the webcam

**Path in [webcam.py](webcam.py)** — `main() → YOLO() → cv2.VideoCapture()`.

The model loads once. The camera supplies one image, called a frame, each time the loop reads it. Run `.venv/bin/python webcam.py`. Look for your camera image and detection boxes. Press **Q** to close.

**Explain aloud** why the model is loaded before the frame loop.

```mermaid
flowchart LR
 A["webcam.main() loads model"] --> B["Open camera"] --> C["Next step · read a frame"]
```

## Step 2. Follow one box onto the screen

**Path in [webcam.py](webcam.py)** — `camera.read() → detector.predict() → result.plot() → cv2.imshow()`.

`frame` is the original camera image. `result` holds YOLO's boxes, labels, and scores. `annotated` is the image produced by drawing those detections. `[0]` chooses the result for the one input image, which can contain several detected objects.

Move a phone through the view and watch its box change. Change `CONFIDENCE_THRESHOLD` from `0.25` to `0.80` and rerun. Only predictions meeting the higher score cutoff qualify. Restore `0.25` afterward.

**Explain aloud** which variable contains numbers and which variable contains the picture with boxes.

```mermaid
flowchart LR
 A["camera.read() returns frame"] --> B["predict() returns detections"] --> C["plot() draws annotated image"] --> D["imshow() displays it"]
 C --> E["Next step · S saves this result"]
```

## Step 3. Save exactly this detection

**Path in [webcam.py](webcam.py)** — `main() → save_capture(frame, result, annotated)`.

Press **S**. The terminal prints the new capture folder. Open `original.png`, `annotated.jpg`, `predictions.json`, and `chart.png` there. All four belong to the same frame and inference result. The JSON contains labels, coordinates, and confidence scores. The chart uses those scores as bar lengths.

The ordinary PNG and JPG files remain available after quitting. Opening one in an image viewer displays that saved file. This version saves directly into `captures/<timestamp>/`.

**Explain aloud** where the displayed person box and its confidence bar get their values.

```mermaid
flowchart LR
 A["S key"] --> B["save_capture() uses existing result"] --> C["Original + boxed image + JSON + confidence chart"]
```

## Step 4. Check predictions against known answers

**Path in [evaluate.py](evaluate.py)** — `main() → read practice JSON → evaluate() → intersection_over_union()`.

Set `INPUT_JSON = ROOT / "data/practice_detections.json"`. Run `.venv/bin/python evaluate.py`. This example supplies reference boxes and predictions in the JSON. It lets you trace the matching rules by hand.

The reference bag `g2` is `[20, 0, 30, 10]`. The predicted bag `p3` is `[22, 0, 32, 10]`. Their shared region is 8 units wide and 10 high, so its area is 80. Together they cover a region 12 wide and 10 high, so its area is 120. **IoU = shared area / total covered area = 80/120 ≈ 0.667.** Extra space in a large predicted box increases the total area and lowers this score.

`evaluate()` keeps confident predictions, checks the same image and class, and chooses the best unused reference by IoU. A reference can be matched once. At both cutoffs `0.50`, `p1` matches `g1`, `p3` matches `g2`, `p2` duplicates an already found person, `p5` has the wrong class, and `p4` is below the confidence cutoff. Expect **TP=2, FP=2, FN=1**.

Raise `IOU_THRESHOLD` to `0.75` and rerun. The bag pair fails the stricter overlap requirement, giving **TP=1, FP=3, FN=2**. Restore `0.50`.

**Explain aloud** why two overlapping predictions for one person earn one true positive.

```mermaid
flowchart LR
 A["Practice records"] --> B["evaluate() filters and matches"] --> C["intersection_over_union() checks locations"] --> D["TP, FP, FN"] --> E["Next step · metrics"]
```

## Step 5. Understand the evaluation chart

**Path in [evaluate.py](evaluate.py)** — `main() → evaluate() → printed precision and recall`, then `save_report() → evaluate()` at 21 cutoffs → CSV and chart.

**Precision** asks how many retained predictions match reference objects. With two matches and two false detections, it is `2/(2+2) = 0.5000`. **Recall** asks how many labeled objects were found. With two matches and one missed object, it is `2/(2+1) = 0.6667`.

Lower `CONFIDENCE_THRESHOLD` to `0.40` in the practice run. `p4` now qualifies, so expect **TP=3, FP=2, FN=0**, precision `0.6000`, and recall `1.0000`. Restore `0.50` afterward.

Open the run's CSV and `precision_recall_vs_confidence.png`. Each point comes from evaluating the same saved predictions at another cutoff. This chart helps inspect the tradeoff between false detections and missed objects. A webcam confidence bar shows the score for a particular prediction.

**Explain aloud** which metric matters when your application must find as many people as possible.

```mermaid
flowchart LR
 A["One set of predictions and references"] --> B["evaluate() at 21 confidence cutoffs"] --> C["CSV rows"] --> D["Precision and recall curves"] --> E["Next step · real photos"]
```

## Step 6. Run the fresh COCO8 benchmark

**Path in [evaluate.py](evaluate.py)** — `main() → collect_detections() → validate_data() → evaluate() → save_report()`.

Set `INPUT_JSON = None` and run `.venv/bin/python evaluate.py`. For each of the four photos, the program reads the matching human label file, converts its normalized box coordinates to pixels, and runs YOLO once on that photo. It compares both sets of boxes in the original image coordinates.

For example, a 200 × 100 image with a box centered at `[0.5, 0.5]` and sized `[0.4, 0.2]` gives `[60, 40, 140, 60]` in pixels. The image and its labels share an ID, so a prediction in one photo cannot match an object in another.

The collector retains candidates at confidence `0.01`. Evaluation normally uses `0.50`, and the chart tries 21 cutoffs. Candidates below `0.01` are unavailable even in the lowest sweep rows. The stored baseline has 17 objects and gives **TP=4, FP=0, FN=13**, precision `1.0000`, recall `0.2353` at `0.50` confidence and IoU.

Open `detections.json`, the CSV, and the chart in the printed output folder. All belong to this dataset run. Four photos check the complete workflow. Measuring your room requires human labels for photos taken in your room.

**Explain aloud** how perfect precision can occur alongside low recall. Then run `.venv/bin/python -m unittest discover -s tests -v` to check the known examples.

```mermaid
flowchart LR
 A["COCO8 photos and labels"] --> B["collect_detections() runs YOLO"] --> C["evaluate() compares boxes"] --> D["JSON + printed metrics + CSV + chart"]
```

## Questions saved for our later discussion

- [ ] Where do the webcam and evaluation programs each enter `main()`, and which command starts each one?
- [ ] What did the earlier signature `def load_detections(path: str | Path) -> dict:` mean piece by piece? Discuss the parameter, the permitted types, and the return annotation using the corresponding JSON-loading code.
- [ ] Where do the predictions come from in practice mode and in fresh benchmark mode? Which calculation belongs to `detector.predict()`, and which belongs to our `evaluate()` and `intersection_over_union()`?

## The complete flow

```mermaid
flowchart TD
 W["python webcam.py"] --> V["Read frame → YOLO → draw → show"]
 V --> S["S → save_capture() → photo, boxed photo, JSON and confidence bars"]
 E["python evaluate.py"] --> I{"INPUT_JSON"}
 I -->|"None"| C["Read labeled COCO8 photos → run YOLO"]
 I -->|"Practice path"| P["Read supplied reference boxes and predictions"]
 C --> M["IoU and one-to-one matching → TP, FP, FN"]
 P --> M
 M --> R["Precision and recall at chosen cutoff"]
 M --> T["save_report() repeats evaluate() at 21 cutoffs → CSV and curve chart"]
```
