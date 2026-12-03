# Learn this object detection project

Follow one result back to the code that produced it. Work through the steps in order, stopping after each experiment to explain what you saw in your own words. Every step names its files and functions first, then follows the data, then ends with a diagram and an interview question.

**What the project does.** It has two separate user-facing workflows. The webcam app shows YOLO detections and saves individual photos with confidence charts. The benchmark command runs YOLO on a labeled image dataset and calculates precision and recall. Clicking **Benchmark** in the webcam window opens that earlier benchmark report. It does not evaluate the photo you just saved. The optional labeled-capture route can evaluate your own saved photos when you supply matching human annotations.

A *detection* contains an object name, a box showing its location, and a confidence score. An *evaluation* compares detections with reference labels and reports correct detections, false detections, and missed objects.

![The webcam window with live detections, saved captures, and a chart](docs/results/webcam-workspace.png)

## Your route through the guide

1. [Open the webcam app](#step-1-open-the-webcam-app)
2. [Follow one phone box onto the screen](#step-2-follow-one-phone-box-onto-the-screen)
3. [Save a frame and open its report](#step-3-save-a-frame-and-open-its-report)
4. [Compare a prediction with a known object](#step-4-compare-a-prediction-with-a-known-object)
5. [Turn matches into useful scores and a chart](#step-5-turn-matches-into-useful-scores-and-a-chart)
6. [Run the labeled-image benchmark](#step-6-run-the-labeled-image-benchmark)
7. [Explain the design and test your understanding](#step-7-explain-the-design-and-test-your-understanding)

## The files, grouped by what they contribute

### Application code

| File | Its part in the output | Main place to look |
| --- | --- | --- |
| [`vision.py`](detection_eval/vision.py) | Chooses webcam or benchmark mode, reads YOLO labels, and turns model results into detection records. Its length comes from these separate jobs and their input checks. | [`main()`](detection_eval/vision.py#L295), [`webcam()`](detection_eval/vision.py#L246), [`benchmark()`](detection_eval/vision.py#L178) |
| [`webcam_ui.py`](detection_eval/webcam_ui.py) | Gets camera frames, runs detection, responds to clicks, and displays the camera, saved photos, and charts. | [`CameraWorker.run()`](detection_eval/webcam_ui.py#L31), [`CaptureWindow`](detection_eval/webcam_ui.py#L96) |
| [`webcam_style.py`](detection_eval/webcam_style.py) | Paints the gallery, controls, and chart panel over the camera view. | [`render_workspace()`](detection_eval/webcam_style.py#L185) |
| [`capture_reports.py`](detection_eval/capture_reports.py) | Processes a saved frame into an image with boxes, a JSON record of predictions, and a chart. | [`process_capture()`](detection_eval/capture_reports.py#L80) |
| [`geometry.py`](detection_eval/geometry.py) | Checks box coordinates and calculates box overlap when an evaluation needs to compare two boxes. | [`intersection_over_union()`](detection_eval/geometry.py#L32) |
| [`evaluator.py`](detection_eval/evaluator.py) | Matches predictions to reference objects and calculates the counts and scores. | [`evaluate()`](detection_eval/evaluator.py#L76) |
| [`cli.py`](detection_eval/cli.py) | Runs the JSON evaluator from the terminal. Its report functions also serve captures and benchmarks. | [`main()`](detection_eval/cli.py#L138), [`export_report()`](detection_eval/cli.py#L93) |
| [`__init__.py`](detection_eval/__init__.py) | The empty file marks `detection_eval` as a regular Python package. Its presence matters, so it has no statements to execute. | The file itself |

`vision.py` has several distinct sections. [`load_yolo_labels()`](detection_eval/vision.py#L103) reads human annotations, [`_prediction_records()`](detection_eval/vision.py#L133) converts YOLO's output, [`_collect_detections()`](detection_eval/vision.py#L157) pairs each image with its label file, [`benchmark()`](detection_eval/vision.py#L178) evaluates a labeled set, and [`webcam()`](detection_eval/vision.py#L246) starts the live app. The input checks around these functions help explain the file's length.

### Inputs and model

| Path | What it contributes |
| --- | --- |
| [`data/practice_detections.json`](data/practice_detections.json) | Five example predictions and three reference objects. It gives the evaluator known answers you can check by hand. |
| `datasets/coco8/`, `datasets/coco8.yaml` | Four local validation images with human labels, plus the map from class numbers to names. |
| `yolo11n.pt` | Pretrained YOLO weights loaded by the detector. |

### Tests

The five files in [`tests/`](tests/) exercise the webcam UI, capture reports, image conversion and benchmark, evaluator and geometry, and terminal interface. They use controlled inputs to check expected outcomes.

### Setup and libraries

[`requirements.txt`](requirements.txt) and [`requirements-vision.txt`](requirements-vision.txt) list the packages. NumPy generates cutoff values, Matplotlib draws charts, Ultralytics runs YOLO, OpenCV reads images and the camera, PyYAML reads class names, and Pillow helps display images. Tkinter supplies the desktop window. `.venv/` stores installed packages and `__pycache__/` stores Python's generated cache files.

### Results and project notes

| Path | What it contains |
| --- | --- |
| `captures/` | Webcam photos and each photo's generated report under `captures/reports/`. |
| `results/` | Generated benchmark reports and terminal sweep outputs. |
| [`docs/results/`](docs/results/) | Example screenshots, tables, and charts that you can open while learning. |
| [`README.md`](README.md), [`.gitignore`](.gitignore), `.git/` | Usage instructions, the list of local files Git leaves out, and Git's project history. |

The older `Object_Detection_Evaluator_Build_Guide.md` described the planned build phases. At the time this guide was written, Git showed that file as deleted from the working folder. The lessons here follow the current Python code.

The file map gives each module a job. The diagrams below follow the calls that actually connect those jobs.

**Webcam workflow, Steps 1–3.** Follow camera frames into the live preview, then save and process one photo. The default output is a confidence chart for that photo.

## Step 1. Open the webcam app

**Files and calls, in order**  
`vision.py` · `main() → webcam()`  
`webcam_ui.py` · `run_webcam() → CaptureWindow.__init__() → worker.start()`  
Background thread · `CameraWorker.run() → vision._load_model() → cv2.VideoCapture()`

**What should appear?** A window titled *Object Detection Evaluator*. The app needs two things to make the preview work. One part listens for clicks and paints the window. Another part reads the camera and runs the detector. That second part is the **worker**. Keeping it on a separate thread lets the window respond while YOLO is busy.

When you run the command below, `main()` reads the word `webcam` and calls `webcam()`. That function checks the settings and passes them to `run_webcam()`. At this point `yolo11n.pt` is the **name of the file to load**. [Choose webcam mode](detection_eval/vision.py#L295) · [Pass the settings to the window](detection_eval/vision.py#L261)

`run_webcam()` creates the worker and the window. During window setup, `self.worker.start()` starts the thread. Inside its `run()`, the worker calls `vision._load_model()` to turn the weights file into a detector, then `cv2.VideoCapture(self.camera)` to open the camera. Loading YOLO once lets every later frame use the same detector. [Create the worker and window](detection_eval/webcam_ui.py#L393) · [Start the worker](detection_eval/webcam_ui.py#L147) · [Load YOLO and open the camera](detection_eval/webcam_ui.py#L38)

**Try it.** Run this from the project root. The separate capture folder keeps any practice photos together for Step 3.

```bash
.venv/bin/python -m detection_eval.vision webcam --capture-dir results/guide-captures
```

**Look for** the live camera view and the model name in the header. Leave the window open for Step 2. If you are studying without a camera, use the saved view in [the project screenshot](docs/results/webcam-workspace.png).

**Interview check.** Where is YOLO loaded, and what would it cost to load it again for every frame?

```mermaid
flowchart TD
    A["vision.py · main → webcam"] --> B["webcam_ui.py · run_webcam creates window and worker"]
    B --> C["CaptureWindow starts CameraWorker.run"]
    C --> D["vision.py · _load_model returns the YOLO detector"]
    D --> E["Worker opens camera with cv2.VideoCapture"]
    E --> F["Step 2 · Read one frame"]
```

## Step 2. Follow one phone box onto the screen

**Files and calls, in order**  
`webcam_ui.py` · `CameraWorker.run() → capture.read() → detector.predict() → result.plot()`  
`webcam_ui.py` · `CaptureWindow._poll() → _paint()`  
`webcam_style.py` · `render_workspace()` returns the finished picture to `_paint()`

A **frame** is one picture from the camera. In the project screenshot, find the gold phone on the left and its label **cell phone 0.52**. The words identify the predicted object type. The rectangle gives its location. The number is YOLO’s confidence score for that particular detection. [View the screenshot](docs/results/webcam-workspace.png)

| Follow one value | What the next function receives |
| --- | --- |
| `success, frame = capture.read()` | A success flag and the original image. [Read the frame](detection_eval/webcam_ui.py#L67) |
| `detector.predict(...)[0]` | YOLO processes a copy of that image. The `[0]` chooses the result for the first image. That result can contain several objects. [Detect objects](detection_eval/webcam_ui.py#L70) |
| `annotated = result.plot(...)` | An image with boxes, names, and scores drawn on it. The worker sends both the original and this annotated image to the window. [Draw the detections](detection_eval/webcam_ui.py#L73) |
| `_poll() → _paint() → render_workspace()` | The window remembers the original for Save. It passes the annotated image to the styling code, which adds the gallery, buttons, and chart panel. The canvas displays the finished picture. [Receive both images](detection_eval/webcam_ui.py#L330) · [Paint the canvas](detection_eval/webcam_ui.py#L182) · [Lay out the controls](detection_eval/webcam_style.py#L185) |

**Try it.** Move a phone slowly through the camera view and watch its rectangle and score. They can change with the angle, lighting, and position. For a repeatable thought experiment, freeze the screenshot’s score at `0.52`. Would that prediction pass a cutoff of `0.60`? It falls below the cutoff. In the app, `conf=self.confidence` supplies this setting to YOLO.

**Interview check.** Point to the call that predicts a box, the call that draws it, and the function that draws the Save button.

```mermaid
flowchart TD
    A["webcam_ui.py · capture.read gets frame"] --> B["detector.predict finds objects"]
    B --> C["result.plot draws boxes and scores"]
    C --> D["CaptureWindow._poll receives original and annotated images"]
    D --> E["_paint calls webcam_style.render_workspace, then displays result"]
    D --> F["Step 3 · save uses the original frame"]
```

## Step 3. Save a frame and open its report

**Files and calls, in order**  
`webcam_ui.py` · `_click() → save() → worker command → CameraWorker._save()`  
`capture_reports.py` · `process_capture() → detector.predict() → vision._prediction_records() → _annotate() → _confidence_chart()` for an unlabeled capture  
`webcam_ui.py` · `_handle_event() → _show_report()`; a thumbnail click calls `select()`

**Try it.** Press **s** in live view. Move the phone after pressing the key. Watch for a new thumbnail and a chart. The terminal prints `Saved` followed by the original PNG’s path. Click the thumbnail to review the saved moment, press **Escape** to return to live view, and press **q** to close.

1. **Freeze the chosen moment.** `save()` hands the worker `self.last_frame.copy()`. The worker’s `_save()` writes that original image with a unique name. This is why the report can still show the phone where it was when you pressed the key. [Choose the image](detection_eval/webcam_ui.py#L222) · [Write its PNG](detection_eval/webcam_ui.py#L85)
2. **Make the report.** `process_capture()` reads that PNG and runs YOLO on it again with a collection cutoff of `0.01`. It saves the collected predictions in `predictions.json`. It uses your display cutoff, normally `0.25`, to decide which boxes to draw in `annotated.jpg`. For an unlabeled capture, `chart.png` shows up to eight of the highest visible scores. When a matching human-label file exists, `process_capture()` calls the evaluator. The chart then shows precision and recall, and `confidence_metrics.csv` appears. Steps 4 and 5 explain those numbers. [Collect and filter predictions](detection_eval/capture_reports.py#L101) · [Evaluate a labeled capture](detection_eval/capture_reports.py#L109) · [Write the report files](detection_eval/capture_reports.py#L136)
3. **Review it on screen.** The worker sends a report event with the output paths. The window displays its chart while live video continues. Clicking the saved thumbnail selects a still and opens its annotated image. If a working camera worker has no cached report for that still, it processes the selected file. The **Benchmark** button opens an earlier dataset report in the same chart panel. [Handle the event](detection_eval/webcam_ui.py#L342) · [Select a photo](detection_eval/webcam_ui.py#L225) · [Show its report](detection_eval/webcam_ui.py#L263) · [Open benchmark report](detection_eval/webcam_ui.py#L279)

**Find the files.** In Explorer, open `results/guide-captures/`. Look for the original `frame-….png` and open the folder with the matching name under `reports/`. Compare the original with `annotated.jpg` and find the same object’s label and score in `predictions.json`.

The capture panel also shows processing time in milliseconds. `process_capture()` measures from the start through reading the photo, running YOLO, drawing the annotated image, and rendering the chart. It records the number before writing the final JSON and publishing the files. If you discuss model efficiency in the interview, describe exactly what this time includes. [Start the timer](detection_eval/capture_reports.py#L93) · [Record the time](detection_eval/capture_reports.py#L149)

**Interview check.** If an unlabeled capture has a bar marked “phone 90%,” what evidence would you need to check whether that box is correct?

```mermaid
flowchart TD
    A["webcam_ui.py · save queues original, _save writes PNG"] --> B["capture_reports.py · process_capture runs YOLO on PNG"]
    B --> C["vision.py · _prediction_records extracts names, boxes and scores"]
    C --> D["capture_reports.py · _annotate and _confidence_chart produce the report"]
    D --> E["webcam_ui.py · _show_report displays chart, select opens saved still"]
```

**Labeled-image evaluation workflow, Steps 4–6.** Start with the practice JSON to learn the scoring rules. Then run the separate COCO8 benchmark on photos that have matching human labels. This workflow uses its own input images and labels.

## Step 4. Compare a prediction with a known object

**Call order.** `cli.main()` → `cli.load_detections()` reads the practice JSON → `evaluator.evaluate()` selects candidate pairs → `geometry.intersection_over_union()` scores each pair → `evaluate()` returns counts → `cli.print_result()` prints them. [Open the command entry point](detection_eval/cli.py#L138).

A detection box tells you where the model thinks a bag is. To check that prediction, you need a reference box for the **same image**, marking where the bag really is. The practice JSON supplies both sides as a small, hand-crafted example. You can predict exactly what the evaluator should say. The webcam command does not read this practice file during live detection. To score a saved webcam frame this way, you need reference labels drawn for that particular frame. [Practice input](data/practice_detections.json) · [Webcam entry point](detection_eval/vision.py#L246)

### Follow one pair of boxes

In `frame-001`, the reference bag `g2` has box `[20, 0, 30, 10]` and predicted bag `p3` has box `[22, 0, 32, 10]` with confidence `0.70`. Read each box as `[left, top, right, bottom]`. The prediction has moved two units to the right. [See the reference and predictions](data/practice_detections.json#L4).

| Horizontal strip | What covers it? | Width |
|---|---|---|
| 20 to 22 | Reference only | 2 |
| 22 to 30 | Both | 8 |
| 30 to 32 | Prediction only | 2 |

Both boxes are 10 units high. Their shared area, the **intersection**, is `8 × 10 = 80`. The full area covered by either box, the **union**, is `(2 + 8 + 2) × 10 = 120`. The shared part occupies `80 / 120 ≈ 0.667` of that footprint. That fraction is **IoU**. An oversized prediction could cover the whole bag yet earn a low IoU because all the extra space also contributes to the union. [See the area calculation](detection_eval/geometry.py#L50).

### From a pair to a score

`evaluate()` keeps predictions that meet the confidence cutoff and starts with the highest score. For each one, it finds unused references with the same image and class, chooses the highest IoU, and records the match when that IoU meets the cutoff. The Python `set` called `used_references` lets each real object earn credit once. [Follow the matching loop](detection_eval/evaluator.py#L90).

| Prediction | What happens with both cutoffs at 0.50? |
|---|---|
| `p1`, person, 0.95 | Matches `g1`. One **true positive**. |
| `p2`, person, 0.85 | Duplicates the person already claimed by `p1`. One **false positive**. |
| `p3`, bag, 0.70 | Matches `g2`. Its IoU of about 0.667 passes. One **true positive**. |
| `p5`, bag, 0.60 | Lands on a person in `frame-002`. The class differs. One **false positive**. |
| `p4`, person, 0.45 | Falls below the confidence cutoff. Reference person `g3` remains unmatched, giving one **false negative**. |

**Try it.** Run these two commands from the project root. Before the second, predict what happens to the bag when the required overlap rises to 0.75.

```bash
.venv/bin/python -m detection_eval.cli data/practice_detections.json
.venv/bin/python -m detection_eval.cli data/practice_detections.json --iou-threshold 0.75
```

The counts change from `TP=2, FP=2, FN=1` to `TP=1, FP=3, FN=2`. The same prediction `p3` now counts as a false positive and its unmatched reference `g2` counts as a missed bag.

**Explain it aloud.** Why can a box have a high model confidence and still fail the IoU check?

```mermaid
flowchart TD
    A["cli.main → load_detections reads both lists"] --> B["evaluator.evaluate filters and sorts predictions"]
    B --> C["geometry.intersection_over_union scores candidate pairs"]
    C --> D["evaluate marks used references and counts TP, FP, FN"]
    D --> E["cli.print_result shows one setting"]
    E -.-> F["Next lesson · What changes when we keep more predictions?"]
```

## Step 5. Turn matches into useful scores and a chart

**Call order.** With `--sweep`, `cli.main()` → `cli.load_detections()` → `cli.export_report()` → `cli.evaluate_sweep()` → `evaluator.evaluate()` once per cutoff. Back in `export_report()`, the code writes the CSV, calls `cli._save_chart()`, and publishes both files. [Follow the sweep](detection_eval/cli.py#L24) · [See the two exports](detection_eval/cli.py#L100).

At the default settings we kept four predictions and matched two. **Precision** asks “Of the predictions I kept, how many were correct?” Here it is `2 / (2 + 2) = 0.5000`. There were three reference objects. **Recall** asks “Of the objects I should have found, how many did I find?” Here it is `2 / (2 + 1) = 0.6667`. The code reports zero when a denominator is zero. [See both formulas](detection_eval/evaluator.py#L112).

**Predict, run, explain.** Keep IoU at 0.50 and lower only the confidence cutoff. Which prediction from Step 4 gets a chance now?

```bash
.venv/bin/python -m detection_eval.cli data/practice_detections.json --confidence-threshold 0.40
```

Expect `TP=3, FP=2, FN=0`, precision `0.6000`, and recall `1.0000`. The person prediction `p4` at 0.45 now qualifies and matches `g3`. Lowering the cutoff helped both metrics on this particular sample. On other images, the extra predictions can also add false positives.

**See all the settings.** The sweep holds IoU fixed and scores the saved predictions at 21 confidence cutoffs, from 0.00 to 1.00. Open the generated chart and follow the recall line from 0.40 to 0.50. The drop corresponds to the single person you just traced.

```bash
.venv/bin/python -m detection_eval.cli data/practice_detections.json --sweep --output-dir results/guide-practice
open results/guide-practice/precision_recall_vs_confidence.png
```

Expect `Saved 21 confidence cutoffs to results/guide-practice`. The adjacent `confidence_metrics.csv` holds the counts behind each point. A capture’s confidence bars show the scores YOLO gave individual detections. The labeled sweep shows how a cutoff affects false alarms and misses. Choosing a cutoff for a real application takes labeled examples from the scenes where it will run.

**Explain it aloud.** Which chart would help you pick a cutoff if missing a person matters, and which metric would you read first?

```mermaid
flowchart TD
    A["cli.main reads practice predictions and references"] --> B["cli.export_report calls evaluate_sweep"]
    B --> C["evaluator.evaluate produces counts and scores for each cutoff"]
    C --> D["export_report writes CSV and calls _save_chart"]
    D --> E["confidence_metrics.csv and precision_recall_vs_confidence.png"]
    E -.-> F["Next lesson · vision.benchmark supplies real labeled images"]
```

## Step 6. Run the labeled-image benchmark

**Files and calls, in order**

1. `vision.main()` calls `benchmark()`, which finds the images, reads the class names and loads the detector. [Benchmark setup](detection_eval/vision.py#L178)
2. `vision._collect_detections()` loops over the photos. It calls `load_yolo_labels()` for the references, then `detector.predict()` and `_prediction_records()` for YOLO's answers. [Per-photo loop](detection_eval/vision.py#L161)
3. `evaluator.evaluate()` calculates the scores at the chosen cutoffs. `cli.export_report()` evaluates the confidence sweep, and `cli.print_result()` shows the chosen scores in the terminal. [Scoring and output](detection_eval/vision.py#L227)

Take the photo named `000000000036.jpg`. The program reads its matching `000000000036.txt`. Each line describes an object using a class number and a box expressed as fractions of image size. To compare it with a YOLO prediction, both boxes need the same coordinates. For example, on a 200 × 100 image, a box centered halfway across and halfway down, with width 0.4 and height 0.2, becomes `[60, 40, 140, 60]` in pixels. Both reference and prediction carry the same photo ID into the evaluator. [Label conversion](detection_eval/vision.py#L83) · [Prediction records](detection_eval/vision.py#L133)

**Run it.** This creates a fresh results folder on your Mac. Keep the same terminal open for the later commands.

```bash
lesson_report=$(mktemp -d /tmp/coco8-lesson.XXXXXX)
.venv/bin/python -m detection_eval.vision benchmark \
  --images datasets/coco8/images/val --labels datasets/coco8/labels/val \
  --names datasets/coco8.yaml --model yolo11n.pt --device cpu \
  --output-dir "$lesson_report"
```

The verified CPU run found **4 matches, 0 false detections and 13 missed objects** at confidence 0.50 and IoU 0.50. All four retained detections matched, giving precision 4/4 = 1.0000. The labels contain 17 objects, giving recall 4/17 = 0.2353. That explains how perfect precision can sit beside low recall.

**Change one thing.** Predict what might happen to the missed objects if more predictions qualify. Reuse the saved candidates and lower confidence to 0.25.

```bash
.venv/bin/python -m detection_eval.cli "$lesson_report/detections.json" \
  --confidence-threshold 0.25 --iou-threshold 0.50
```

You should see `TP=9, FP=4, FN=8` for these saved candidates. Lowering the cutoff recovered five more objects and admitted four false detections. The JSON stores 71 candidates collected at 0.01. The CSV holds 21 cutoff rows, and `precision_recall_vs_confidence.png` plots those rows. [Example chart](docs/results/coco8-confidence-chart.png)

**See this run in the app.** Launch `.venv/bin/python -m detection_eval.vision webcam --report-dir "$lesson_report"` and click **Benchmark**. The window reads the saved JSON and CSV, draws the curves, and displays the summary for the 0.50 confidence row. Press **q** to close. [Button handler](detection_eval/webcam_ui.py#L279)

**Interview check.** “Does this prove how well the detector works in my room?” Four COCO8 validation photos exercise the full workflow. To measure performance in your room, label photos taken there and evaluate those exact images. To compare two models, run each on the same labeled photos with the same evaluation settings. If the question is *efficiency*, also measure processing time on the same hardware under the same conditions. Precision and recall describe detection quality.

```mermaid
flowchart TD
  A["vision.benchmark()"] --> B["_collect_detections() pairs each photo and label file"]
  B --> C["Reference boxes and YOLO predictions"]
  C --> D["evaluator.evaluate() counts matches and misses"]
  C --> E["cli.export_report() tests 21 cutoffs"]
  D --> F["cli.print_result() shows chosen scores"]
  E --> G["CSV and PNG saved beside detections.json"]
  G --> H["webcam_ui._show_benchmark() displays the saved run"]
```

## Step 7. Explain the design and test your understanding

**Files and calls, in order**  
`tests/test_evaluator.py` calls `geometry.intersection_over_union()` and `evaluator.evaluate()`. The other test files call the report, terminal, vision, and window code with controlled examples. Running the test suite checks that the results you learned to explain still hold. [Geometry and matching tests](tests/test_evaluator.py#L24) · [Capture report tests](tests/test_capture_reports.py#L31) · [Webcam tests](tests/test_webcam_ui.py#L19)

**Try it.** Run all tests from the project root.

```bash
.venv/bin/python -m unittest discover -s tests -q
```

The current project prints `Ran 70 tests` and `OK`. One test checks that two predictions for one person produce one match and one false detection. Another checks that a box with zero width causes a clear error. These checks make changes to matching and box handling easier to review. [Duplicate test](tests/test_evaluator.py#L82) · [Invalid box test](tests/test_evaluator.py#L37)

**Trace one design choice.** `vision.py` converts YOLO output into records with an image ID, class label, box, and confidence. `evaluator.py` accepts those records, so the same evaluation can be used by the JSON command, labeled captures, and the four-image benchmark. `cli.py` supplies reusable report functions to captures and benchmarks as well as terminal users. The code's modules follow the jobs you traced through the diagrams. [Prediction record](detection_eval/vision.py#L133) · [Shared evaluator](detection_eval/evaluator.py#L76) · [Report exporter](detection_eval/cli.py#L93)

**Practice a short explanation aloud.** Use the code paths you can show on screen.

> A webcam frame goes to YOLO, which returns boxes, labels, and confidence scores. The window draws these detections, and saving a frame produces a photo report. A separate benchmark command runs YOLO on labeled images, then uses box overlap to decide matches and calculate precision and recall. Its sweep shows how changing the confidence cutoff changes the results. The Benchmark button in the webcam window displays that saved report.

During the interview, point to the function named in each sentence and describe the parts you personally implemented or changed. If asked about an unexpected result, name the input, the cutoff, and the function where you would inspect the value. For example, a missing box could come from the model's confidence cutoff, while a missed match could come from the class, image ID, or IoU check. [Live prediction](detection_eval/webcam_ui.py#L70) · [Matching decisions](detection_eval/evaluator.py#L90)

**Interview check.** Explain why a photo with a high-confidence phone box still needs a matching human label before it can contribute to recall.

```mermaid
flowchart TD
    A["Run tests and inspect known outcomes"] --> B["Point to the code that produces each outcome"]
    B --> C["Explain a live detection, a saved report, and a labeled evaluation"]
    C --> D["Whole-project diagram below"]
```

## The whole project in one diagram

Start at the command you ran. The webcam, benchmark, and JSON commands begin as separate workflows. Arrows follow calls or data passed between functions. The Benchmark button reads a saved report.

```mermaid
flowchart TD
  W["vision.main() · webcam"] --> U["vision.webcam() → webcam_ui.run_webcam()"]
  U --> K["CameraWorker.run() loads YOLO and opens the camera"]
  K --> L["capture.read() → detector.predict() → result.plot()"]
  L --> P["webcam_ui._poll() → _paint() → webcam_style.render_workspace()"]
  P --> V["Live preview, boxes and controls"]
  V -->|Save| S["webcam_ui.save() → worker._save() writes original PNG"]
  S --> R["capture_reports.process_capture() predicts on saved photo"]
  R --> A["_annotate() and chart code save the photo report"]
  A --> G["webcam_ui._show_report() displays chart and selected still"]
  V -->|Thumbnail| H["webcam_ui.select() opens saved photo"]
  H -->|Cached report| G
  H -->|Needs processing| R
  R -->|Matching human labels| LL["vision.load_yolo_labels() reads reference boxes"]
  LL --> E1
  LL --> X
  E1 -->|Capture scores| G

  B["vision.main() · benchmark"] --> C["vision.benchmark() → _collect_detections()"]
  C --> J["Human labels + YOLO predictions → detections.json"]
  J --> E1["evaluator.evaluate() uses geometry.intersection_over_union()"]
  J --> X["cli.export_report() → evaluate_sweep()"]
  E1 -->|Benchmark or terminal scores| O["cli.print_result() prints scores"]
  X --> E2["evaluator.evaluate() repeated at 21 confidence cutoffs"]
  E2 --> F["confidence_metrics.csv and precision_recall_vs_confidence.png"]
  F -->|Saved benchmark| T["webcam_ui._show_benchmark() reads the report"]
  V -->|Benchmark button opens existing report| T

  Q["cli.main() · practice or saved JSON"] --> I["cli.load_detections() reads records"]
  I -->|One cutoff| E1
  I -->|Sweep| X
```
