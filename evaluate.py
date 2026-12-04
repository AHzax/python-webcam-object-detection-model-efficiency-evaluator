"""Run YOLO on COCO8 and explain its results with IoU, precision and recall."""

import csv
import json
import math
from datetime import datetime
from numbers import Real
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = "yolo11n.pt"
DEVICE = "cpu"
IMAGE_DIR = ROOT / "datasets/coco8/images/val"
LABEL_DIR = ROOT / "datasets/coco8/labels/val"
OUTPUT_DIR = ROOT / "results"
COLLECTION_CUTOFF = 0.01
CONFIDENCE_THRESHOLD = 0.50
IOU_THRESHOLD = 0.50
INPUT_JSON = None  # Set to ROOT / "data/practice_detections.json" for the worked example.


def validate_box(box, context="box"):
    """Check ordinary image coordinates once, before evaluating them."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"{context}: expected four coordinates")
    if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
           for value in box):
        raise ValueError(f"{context}: coordinates must be finite numbers")
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        raise ValueError(f"{context}: width and height must be positive")


def validate_data(data):
    """Validate either the practice JSON or freshly collected detections."""
    if not isinstance(data, dict):
        raise ValueError("Expected ground_truth and predictions lists")
    for name in ("ground_truth", "predictions"):
        if not isinstance(data.get(name), list):
            raise ValueError(f"{name}: expected a list")
        used_ids = set()
        for index, record in enumerate(data[name]):
            context = f"{name}[{index}]"
            if not isinstance(record, dict):
                raise ValueError(f"{context}: expected an object")
            if any(not isinstance(record.get(field), str) for field in ("id", "image", "label")):
                raise ValueError(f"{context}: id, image and label must be strings")
            if record["id"] in used_ids:
                raise ValueError(f"{context}: duplicate id {record['id']}")
            used_ids.add(record["id"])
            validate_box(record.get("box"), f"{context}.box")
            if name == "predictions":
                score = record.get("confidence")
                if (isinstance(score, bool) or not isinstance(score, Real)
                        or not math.isfinite(score) or not 0 <= score <= 1):
                    raise ValueError(f"{context}.confidence: expected a number from 0 to 1")


def intersection_over_union(box_a, box_b):
    """Return the shared area divided by the combined area of two valid boxes."""
    intersection_width = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    intersection_height = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    intersection_area = intersection_width * intersection_height
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union_area = area_a + area_b - intersection_area
    return intersection_area / union_area


def evaluate(ground_truth, predictions, confidence_threshold=0.5, iou_threshold=0.5):
    """Match each prediction to at most one unused object in the same image/class."""
    if (isinstance(confidence_threshold, bool) or not isinstance(confidence_threshold, Real)
            or not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1):
        raise ValueError("Confidence threshold must be between 0 and 1")
    if (isinstance(iou_threshold, bool) or not isinstance(iou_threshold, Real)
            or not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1):
        raise ValueError("IoU threshold must be above 0 and at most 1")
    retained = [item for item in predictions if item["confidence"] >= confidence_threshold]
    retained.sort(key=lambda item: (-item["confidence"], item["id"]))
    references = sorted(ground_truth, key=lambda item: item["id"])
    used_ids = set()
    for prediction in retained:
        best_reference = None
        best_iou = -1
        for reference in references:
            if (reference["id"] in used_ids or reference["image"] != prediction["image"]
                    or reference["label"] != prediction["label"]):
                continue
            overlap = intersection_over_union(prediction["box"], reference["box"])
            if overlap > best_iou:
                best_reference = reference
                best_iou = overlap
        if best_reference is not None and best_iou >= iou_threshold:
            used_ids.add(best_reference["id"])
    tp = len(used_ids)
    fp = len(retained) - tp
    fn = len(ground_truth) - tp
    return {
        "confidence_threshold": confidence_threshold, "iou_threshold": iou_threshold,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def collect_detections():
    """Run one fresh prediction per COCO8 photo and read its matching human labels."""
    import cv2
    from ultralytics import YOLO

    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No COCO8 validation JPGs found in {IMAGE_DIR}")
    detector = YOLO(str(ROOT / MODEL))
    data = {"ground_truth": [], "predictions": []}
    for path in image_paths:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Could not read image {path}")
        height, width = frame.shape[:2]
        label_path = LABEL_DIR / f"{path.stem}.txt"
        for line_number, line in enumerate(label_path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            context = f"{label_path}:{line_number}"
            if len(fields) != 5:
                raise ValueError(f"{context}: expected class_id center_x center_y width height")
            try:
                class_id = int(fields[0])
                center_x, center_y, box_width, box_height = map(float, fields[1:])
            except ValueError as error:
                raise ValueError(f"{context}: expected a class ID and four numeric coordinates") from error
            if class_id not in detector.names:
                raise ValueError(f"{context}: unknown COCO class {class_id}")
            if any(not math.isfinite(value) or not 0 <= value <= 1
                   for value in (center_x, center_y, box_width, box_height)):
                raise ValueError(f"{context}: normalized coordinates must be between 0 and 1")
            data["ground_truth"].append({
                "id": f"{path.name}:g{line_number}", "image": path.name,
                "label": detector.names[class_id], "class_id": class_id,
                "box": [(center_x - box_width / 2) * width,
                        (center_y - box_height / 2) * height,
                        (center_x + box_width / 2) * width,
                        (center_y + box_height / 2) * height],
            })
        result = detector.predict(frame, conf=COLLECTION_CUTOFF, device=DEVICE, verbose=False)[0]
        for index, box in enumerate(result.boxes):
            class_id = int(box.cls.item())
            data["predictions"].append({
                "id": f"{path.name}:p{index}", "image": path.name,
                "label": detector.names[class_id], "class_id": class_id,
                "box": box.xyxy[0].cpu().tolist(), "confidence": float(box.conf.item()),
            })
    data["metadata"] = {
        "model": MODEL, "device": DEVICE,
        "dataset": {"images": str(IMAGE_DIR), "labels": str(LABEL_DIR)},
        "image_count": len(image_paths), "collection_cutoff": COLLECTION_CUTOFF,
        "confidence_threshold": CONFIDENCE_THRESHOLD, "iou_threshold": IOU_THRESHOLD,
    }
    return data


def save_report(data, output_dir):
    """Evaluate 21 rounded confidence cutoffs and save the JSON, CSV and chart."""
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "detections.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    rows = []
    for cutoff in np.round(np.linspace(0, 1, 21), 2):
        rows.append(evaluate(data["ground_truth"], data["predictions"], float(cutoff), IOU_THRESHOLD))
    with (output_dir / "confidence_metrics.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure, axes = plt.subplots(figsize=(8, 4.8), layout="constrained")
    cutoffs = [row["confidence_threshold"] for row in rows]
    axes.plot(cutoffs, [row["precision"] for row in rows], marker="o", label="Precision")
    axes.plot(cutoffs, [row["recall"] for row in rows], marker="s", label="Recall")
    axes.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence threshold", ylabel="Metric value",
             title=f"Detection metrics at IoU threshold {IOU_THRESHOLD:g}")
    axes.grid(alpha=0.25)
    axes.legend()
    figure.savefig(output_dir / "precision_recall_vs_confidence.png", dpi=160)
    plt.close(figure)


def main():
    if INPUT_JSON is None:
        data = collect_detections()
        print(f"Evaluated {data['metadata']['image_count']} images using {MODEL} on {DEVICE}")
        print(f"Prediction collection cutoff = {COLLECTION_CUTOFF:.2f}")
        name = "coco8"
    else:
        data = json.loads(Path(INPUT_JSON).read_text())
        name = Path(INPUT_JSON).stem
    validate_data(data)
    result = evaluate(data["ground_truth"], data["predictions"], CONFIDENCE_THRESHOLD, IOU_THRESHOLD)
    print(f"Confidence threshold = {result['confidence_threshold']:.2f}")
    print(f"IoU threshold = {result['iou_threshold']:.2f}")
    print(f"TP={result['tp']}, FP={result['fp']}, FN={result['fn']}")
    print(f"Precision={result['precision']:.4f}")
    print(f"Recall={result['recall']:.4f}")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = OUTPUT_DIR / f"{name}-{timestamp}"
    save_report(data, output_dir)
    print(f"Saved detections and confidence sweep to {output_dir}")


if __name__ == "__main__":
    main()
