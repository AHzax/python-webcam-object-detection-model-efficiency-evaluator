"""Process saved webcam frames into images and charts for the desktop viewer."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .cli import export_report, publish_files
from .evaluator import EvaluationResult, evaluate, validate_dataset, validate_threshold


@dataclass(frozen=True)
class CaptureReport:
    path: Path
    annotated_path: Path
    chart_path: Path
    predictions: list[dict]
    confidence_threshold: float
    processing_ms: float
    evaluation: EvaluationResult | None
    chart_title: str
    note: str


def _confidence_chart(predictions: list[dict], path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8.0, 2.8), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    selected = sorted(predictions, key=lambda record: (-record["confidence"], record["id"]))[:8]
    if selected:
        positions = list(range(len(selected)))
        scores = [record["confidence"] for record in selected]
        axes.barh(positions, scores, height=0.58, color="#3867e8")
        axes.set_yticks(positions, [record["label"] for record in selected])
        axes.invert_yaxis()
        for position, score in zip(positions, scores):
            axes.text(score + 0.025, position, f"{score:.0%}", va="center", fontsize=10)
    else:
        axes.text(0.5, 0.5, "No detections at this cutoff", ha="center", va="center", transform=axes.transAxes)
        axes.set_yticks([])
    axes.set(xlim=(0, 1.18), xlabel="Model confidence", xticks=[0, 0.25, 0.5, 0.75, 1])
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color("#dfe5ee")
    axes.tick_params(axis="both", length=0, labelcolor="#354259")
    axes.grid(axis="x", alpha=0.15)
    axes.set_axisbelow(True)
    figure.savefig(path, dpi=150)


def _annotate(frame, predictions: list[dict]):
    import cv2

    annotated = frame.copy()
    height, width = frame.shape[:2]
    scale = max(0.5, min(1.0, width / 1200))
    thickness = max(1, round(width / 700))
    for record in predictions:
        x1, y1, x2, y2 = [round(value) for value in record["box"]]
        x1, x2 = max(0, x1), min(width - 1, x2)
        y1, y2 = max(0, y1), min(height - 1, y2)
        label = f"{record['label']} {record['confidence']:.0%}"
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        label_y = max(text_height + baseline + 8, y1)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (232, 103, 56), thickness)
        cv2.rectangle(
            annotated, (x1, label_y - text_height - baseline - 8),
            (x1 + text_width + 12, label_y), (232, 103, 56), -1,
        )
        cv2.putText(
            annotated, label, (x1 + 6, label_y - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA,
        )
    return annotated


def process_capture(
    path: str | Path,
    detector,
    device: str = "cpu",
    confidence_threshold: float = 0.25,
    labels_dir: str | Path | None = None,
    iou_threshold: float = 0.5,
) -> CaptureReport:
    """Save a confidence chart or a labeled evaluation while preserving the original."""
    import cv2

    from .vision import COLLECTION_CUTOFF, _normalize_names, _prediction_records, load_yolo_labels

    started = perf_counter()
    path = Path(path)
    confidence_threshold = validate_threshold(confidence_threshold, "confidence_threshold")
    iou_threshold = validate_threshold(iou_threshold, "iou_threshold", allow_zero=False)
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"{path}: could not decode capture")
    names = _normalize_names(detector.names, "model.names")
    results = detector.predict(source=frame.copy(), conf=COLLECTION_CUTOFF, device=device, verbose=False)
    if len(results) != 1:
        raise ValueError(f"{path}: expected one inference result")
    predictions = _prediction_records(results[0], path.name, names)
    validate_dataset({"ground_truth": [], "predictions": predictions})
    visible = [record for record in predictions if record["confidence"] >= confidence_threshold]
    ground_truth = None
    note = "Model scores for this capture. Reference labels are required for precision and recall."
    if labels_dir is not None:
        label_path = Path(labels_dir) / f"{path.stem}.txt"
        if label_path.is_file():
            height, width = frame.shape[:2]
            ground_truth = load_yolo_labels(label_path, path.name, width, height, names)
            note = f"Evaluated against {label_path.name} at IoU {iou_threshold:.2f}."
        else:
            note = f"Reference labels are missing at {label_path}. Showing model confidence."
    evaluation = None
    chart_title = "Detection confidence"
    if len(visible) > 8:
        chart_title = "Top 8 detection scores"
    if ground_truth is not None:
        evaluation = evaluate(ground_truth, predictions, confidence_threshold, iou_threshold)
        chart_title = "Precision and recall"
    model_path = getattr(detector, "ckpt_path", None)
    metadata = {
        "image": str(path.resolve()),
        "model": str(model_path) if isinstance(model_path, (str, Path)) else type(detector).__name__,
        "device": device,
        "collection_cutoff": COLLECTION_CUTOFF,
        "confidence_threshold": confidence_threshold,
        "iou_threshold": iou_threshold,
        "chart_title": chart_title,
        "has_reference_labels": ground_truth is not None,
        "evaluation": asdict(evaluation) if evaluation is not None else None,
    }
    output_dir = path.parent / "reports" / path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".capture-", dir=output_dir) as staging:
        staging = Path(staging)
        if not cv2.imwrite(str(staging / "annotated.jpg"), _annotate(frame, visible)):
            raise OSError(f"{staging / 'annotated.jpg'}: could not save annotated capture")
        payload = {"metadata": metadata, "predictions": predictions}
        if ground_truth is not None:
            payload["ground_truth"] = ground_truth
            export_report(ground_truth, predictions, staging, iou_threshold)
            (staging / "precision_recall_vs_confidence.png").replace(staging / "chart.png")
        else:
            _confidence_chart(visible, staging / "chart.png")
        metadata["processing_ms"] = (perf_counter() - started) * 1000
        (staging / "predictions.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        filenames = ["annotated.jpg", "chart.png", "predictions.json"]
        if ground_truth is not None:
            filenames.append("confidence_metrics.csv")
        previous_metrics = output_dir / "confidence_metrics.csv"
        retired_metrics = staging / "previous-confidence_metrics.csv"
        if ground_truth is None and previous_metrics.is_file():
            previous_metrics.replace(retired_metrics)
        try:
            publish_files(staging, output_dir, filenames)
        except OSError:
            if retired_metrics.exists():
                retired_metrics.replace(previous_metrics)
            raise
    return CaptureReport(
        path=path,
        annotated_path=output_dir / "annotated.jpg",
        chart_path=output_dir / "chart.png",
        predictions=predictions,
        confidence_threshold=confidence_threshold,
        processing_ms=metadata["processing_ms"],
        evaluation=evaluation,
        chart_title=chart_title,
        note=note,
    )
