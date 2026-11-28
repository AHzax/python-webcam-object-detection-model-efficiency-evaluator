"""YOLO webcam preview and evaluation of images with YOLO-format labels."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .evaluator import evaluate, validate_dataset, validate_threshold
from .geometry import validate_box


COLLECTION_CUTOFF = 0.01
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _opencv():
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "OpenCV is required. Run python -m pip install -r requirements-vision.txt"
        ) from error
    return cv2


def _load_model(model: str):
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is required. Run python -m pip install -r requirements-vision.txt"
        ) from error
    try:
        return YOLO(model)
    except Exception as error:
        raise RuntimeError(f"Could not load model {model!r}: {error}") from error


def _normalize_names(names, context: str) -> dict[int, str]:
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:
        raise ValueError(f"{context}: names must be a nonempty list or class-ID mapping")
    normalized = {}
    for key, name in names.items():
        if isinstance(key, bool) or not isinstance(key, (int, str)):
            raise ValueError(f"{context}: invalid class ID {key!r}")
        try:
            class_id = int(key)
        except ValueError as error:
            raise ValueError(f"{context}: invalid class ID {key!r}") from error
        if class_id < 0 or class_id in normalized:
            raise ValueError(f"{context}: invalid or duplicate class ID {key!r}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{context}: class {class_id} must have a nonempty string name")
        normalized[class_id] = name
    if len(set(normalized.values())) != len(normalized):
        raise ValueError(f"{context}: class names must be unique")
    return normalized


def load_class_names(path: str | Path) -> dict[int, str]:
    """Read a dataset YAML file with a names list or class-ID mapping."""
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError(
            "PyYAML is required. Run python -m pip install -r requirements-vision.txt"
        ) from error
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError(f"{path}: missing names list or mapping")
    return _normalize_names(data["names"], str(path))


def normalized_box_to_xyxy(
    values, width: int, height: int, context: str = "box"
) -> list[float]:
    """Convert normalized center-x, center-y, width, height to original pixels."""
    width, height = validate_box([0, 0, width, height], f"{context} image dimensions")[2:]
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise ValueError(f"{context}: expected four finite normalized numbers in [0, 1]")
    center_x, center_y, box_width, box_height = [
        validate_threshold(value, f"{context}[{index}]")
        for index, value in enumerate(values)
    ]
    box = [
        (center_x - box_width / 2) * width,
        (center_y - box_height / 2) * height,
        (center_x + box_width / 2) * width,
        (center_y + box_height / 2) * height,
    ]
    return list(validate_box(box, context))


def load_yolo_labels(
    path: str | Path, image_id: str, width: int, height: int, names: dict[int, str]
) -> list[dict]:
    """Load one image's labels. Empty files represent zero annotated objects."""
    path = Path(path)
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        context = f"{path}:{line_number}"
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{context}: expected class_id center_x center_y width height")
        try:
            class_id = int(fields[0])
            values = [float(value) for value in fields[1:]]
        except ValueError as error:
            raise ValueError(f"{context}: expected an integer class ID and numeric box") from error
        if class_id not in names:
            raise ValueError(f"{context}: unknown class ID {class_id}")
        records.append({
            "id": f"{image_id}:g{line_number}",
            "image": image_id,
            "label": names[class_id],
            "class_id": class_id,
            "box": normalized_box_to_xyxy(values, width, height, context),
        })
    return records


def _prediction_records(result, image_id: str, names: dict[int, str]) -> list[dict]:
    if result.boxes is None:
        raise ValueError("The selected model must produce object-detection boxes")
    boxes = result.boxes.xyxy.cpu().tolist()
    classes = result.boxes.cls.cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    records = []
    for index, (box, class_value, score) in enumerate(zip(boxes, classes, scores, strict=True)):
        if not math.isfinite(class_value) or int(class_value) != class_value:
            raise ValueError(f"{image_id}: prediction {index} has invalid class ID {class_value}")
        class_id = int(class_value)
        if class_id not in names:
            raise ValueError(f"{image_id}: prediction {index} has unknown class ID {class_id}")
        records.append({
            "id": f"{image_id}:p{index}",
            "image": image_id,
            "label": names[class_id],
            "class_id": class_id,
            "confidence": float(score),
            "box": box,
        })
    return records


def _collect_detections(image_paths, image_root, label_root, names, detector, device):
    cv2 = _opencv()
    ground_truth = []
    predictions = []
    for path in image_paths:
        relative_path = path.relative_to(image_root)
        image_id = relative_path.as_posix()
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"{path}: could not decode image")
        height, width = frame.shape[:2]
        ground_truth.extend(load_yolo_labels(
            label_root / relative_path.with_suffix(".txt"), image_id, width, height, names
        ))
        results = detector.predict(source=frame, conf=COLLECTION_CUTOFF, device=device, verbose=False)
        if len(results) != 1:
            raise ValueError(f"{path}: expected one inference result, received {len(results)}")
        predictions.extend(_prediction_records(results[0], image_id, names))
    return {"ground_truth": ground_truth, "predictions": predictions}


def benchmark(
    images: str | Path,
    labels: str | Path,
    names: str | Path,
    model: str = "yolo11n.pt",
    device: str = "cpu",
    output_dir: str | Path = "results",
    confidence_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    *,
    detector=None,
) -> dict:
    """Run a detector on labeled images and save reusable detections and a sweep."""
    from .cli import export_report, print_result, publish_files

    confidence_threshold = validate_threshold(confidence_threshold, "confidence_threshold")
    iou_threshold = validate_threshold(iou_threshold, "iou_threshold", allow_zero=False)
    image_root, label_root = Path(images), Path(labels)
    if not image_root.is_dir():
        raise ValueError(f"{image_root}: image directory does not exist")
    if not label_root.is_dir():
        raise ValueError(f"{label_root}: label directory does not exist")
    image_paths = sorted(
        path for path in image_root.rglob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
    )
    if not image_paths:
        raise ValueError(f"{image_root}: no supported images found")
    dataset_names = load_class_names(names)
    if detector is None:
        detector = _load_model(str(model))
    model_names = _normalize_names(detector.names, "model.names")
    if dataset_names != model_names:
        raise ValueError(f"{names}: dataset class IDs and names must match the model's class map")
    data = _collect_detections(image_paths, image_root, label_root, dataset_names, detector, device)
    validate_dataset(data)
    data["metadata"] = {
        "model": str(model),
        "device": device,
        "dataset": {
            "images": str(image_root.resolve()),
            "labels": str(label_root.resolve()),
            "names": str(Path(names).resolve()),
        },
        "image_count": len(image_paths),
        "collection_cutoff": COLLECTION_CUTOFF,
        "confidence_threshold": confidence_threshold,
        "iou_threshold": iou_threshold,
    }
    result = evaluate(data["ground_truth"], data["predictions"], confidence_threshold, iou_threshold)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".benchmark-", dir=output_dir) as staging_dir:
        staging_dir = Path(staging_dir)
        (staging_dir / "detections.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        export_report(data["ground_truth"], data["predictions"], staging_dir, iou_threshold)
        publish_files(staging_dir, output_dir, (
            "detections.json", "confidence_metrics.csv", "precision_recall_vs_confidence.png"
        ))
    print(f"Evaluated {len(image_paths)} images using {model} on {device}")
    print(f"Prediction collection cutoff = {COLLECTION_CUTOFF:.2f}")
    print_result(result)
    print(f"Saved detections and confidence sweep to {output_dir}")
    return data


def webcam(
    camera: int = 0,
    model: str = "yolo11n.pt",
    device: str = "cpu",
    confidence_threshold: float = 0.25,
    capture_dir: str | Path | None = None,
    labels_dir: str | Path | None = None,
    report_dir: str | Path = "results/coco8",
) -> None:
    """Open the capture workspace with live detection, gallery, and charts."""
    from .webcam_ui import run_webcam

    confidence_threshold = validate_threshold(confidence_threshold, "confidence_threshold")
    if isinstance(camera, bool) or not isinstance(camera, int) or camera < 0:
        raise ValueError("camera must be a nonnegative device index")
    run_webcam(
        camera=camera,
        model=model,
        device=device,
        confidence_threshold=confidence_threshold,
        capture_dir=Path(capture_dir) if capture_dir is not None else Path("captures"),
        labels_dir=Path(labels_dir) if labels_dir is not None else None,
        report_dir=Path(report_dir),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    camera_parser = subparsers.add_parser("webcam", help="Preview live YOLO detections")
    camera_parser.add_argument("--camera", type=int, default=0)
    camera_parser.add_argument("--model", default="yolo11n.pt")
    camera_parser.add_argument("--device", default="cpu")
    camera_parser.add_argument("--confidence-threshold", type=float, default=0.25)
    camera_parser.add_argument("--capture-dir", type=Path, default=Path("captures"))
    camera_parser.add_argument("--labels-dir", type=Path, help="Optional YOLO reference labels for saved captures")
    camera_parser.add_argument("--report-dir", type=Path, default=Path("results/coco8"), help="Existing benchmark report to view in the workspace")
    benchmark_parser = subparsers.add_parser("benchmark", help="Evaluate images with YOLO-format labels")
    benchmark_parser.add_argument("--images", type=Path, required=True)
    benchmark_parser.add_argument("--labels", type=Path, required=True)
    benchmark_parser.add_argument("--names", type=Path, required=True)
    benchmark_parser.add_argument("--model", default="yolo11n.pt")
    benchmark_parser.add_argument("--device", default="cpu")
    benchmark_parser.add_argument("--output-dir", type=Path, default=Path("results"))
    benchmark_parser.add_argument("--confidence-threshold", type=float, default=0.5)
    benchmark_parser.add_argument("--iou-threshold", type=float, default=0.5)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    options = vars(args).copy()
    command = options.pop("command")
    try:
        if command == "webcam":
            webcam(**options)
        else:
            benchmark(**options)
    except ImportError as error:
        parser.exit(
            1, f"error: Missing dependency ({error}). Run python -m pip install -r requirements-vision.txt\n"
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
