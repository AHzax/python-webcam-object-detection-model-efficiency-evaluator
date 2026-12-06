"""Run YOLO on COCO8 and explain its results with IoU, precision and recall."""

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "yolo11n.pt"
DEVICE = "cpu"
IMAGE_DIR = ROOT / "datasets/coco8/images/val"
LABEL_DIR = ROOT / "datasets/coco8/labels/val"
OUTPUT_DIR = ROOT / "results"
CONFIDENCE_THRESHOLD = 0.50
IOU_THRESHOLD = 0.50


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

    retained = [item for item in predictions if item["confidence"] >= confidence_threshold]
    retained.sort(key=lambda item: (-item["confidence"], item["id"]))
    unmatched_truth = sorted(ground_truth, key=lambda item: item["id"])
    for prediction in retained:
        best_match = None
        best_iou = -1
        for reference in unmatched_truth:
            if (reference["image"] == prediction["image"]
                    and reference["label"] == prediction["label"]):
                overlap = intersection_over_union(prediction["box"], reference["box"])
                if overlap > best_iou:
                    best_match = reference
                    best_iou = overlap
        if best_match is not None and best_iou >= iou_threshold:
            unmatched_truth.remove(best_match)
    fn = len(unmatched_truth)
    tp = len(ground_truth) - fn
    fp = len(retained) - tp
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
            class_id = int(fields[0])
            center_x, center_y, box_width, box_height = map(float, fields[1:])
            data["ground_truth"].append({
                "id": f"{path.name}:g{line_number}", "image": path.name,
                "label": detector.names[class_id], "class_id": class_id,
                "box": [(center_x - box_width / 2) * width,
                        (center_y - box_height / 2) * height,
                        (center_x + box_width / 2) * width,
                        (center_y + box_height / 2) * height],
            })
        result = detector.predict(frame, conf=CONFIDENCE_THRESHOLD, device=DEVICE, verbose=False)[0]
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
        "image_count": len(image_paths),
        "confidence_threshold": CONFIDENCE_THRESHOLD, "iou_threshold": IOU_THRESHOLD,
    }
    return data


def main():
    arguments = sys.argv[1:]
    if arguments not in ([], ["practice"]):
        raise SystemExit("Run python evaluate.py or python evaluate.py practice.")
    if arguments == ["practice"]:
        data = json.loads((ROOT / "data/practice_detections.json").read_text())
        name = "practice"
    else:
        data = collect_detections()
        print(f"Evaluated {data['metadata']['image_count']} images using {MODEL} on {DEVICE}")
        name = "coco8"
    result = evaluate(data["ground_truth"], data["predictions"], CONFIDENCE_THRESHOLD, IOU_THRESHOLD)
    print(f"Confidence threshold = {result['confidence_threshold']:.2f}")
    print(f"IoU threshold = {result['iou_threshold']:.2f}")
    print(f"TP={result['tp']}, FP={result['fp']}, FN={result['fn']}")
    print(f"Precision={result['precision']:.4f}")
    print(f"Recall={result['recall']:.4f}")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = OUTPUT_DIR / f"{name}-{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    output_path = output_dir / "detections.json"
    output_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"Saved detections to {output_path}")


if __name__ == "__main__":
    main()
