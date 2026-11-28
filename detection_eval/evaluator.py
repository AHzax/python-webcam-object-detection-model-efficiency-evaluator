"""Deterministic, confidence-ordered one-to-one detection evaluation."""

from collections import defaultdict
from dataclasses import dataclass
import math
from numbers import Real

from .geometry import intersection_over_union, validate_box


@dataclass(frozen=True)
class EvaluationResult:
    confidence_threshold: float
    iou_threshold: float
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float


def validate_threshold(value: object, name: str, allow_zero: bool = True) -> float:
    """Validate confidence [0, 1] or IoU (0, 1] cutoffs."""
    interval = "[0, 1]" if allow_zero else "(0, 1]"
    message = f"{name} must be a finite number in {interval}"
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(message)
    try:
        threshold = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if not math.isfinite(threshold) or threshold > 1 or threshold < 0:
        raise ValueError(message)
    if not allow_zero and threshold == 0:
        raise ValueError(message)
    return threshold


def _validate_records(records: object, name: str) -> list[dict]:
    if not isinstance(records, list):
        raise ValueError(f"{name} must be an array")
    validated = []
    seen_ids = set()
    for index, record in enumerate(records):
        context = f"{name}[{index}]"
        if not isinstance(record, dict):
            raise ValueError(f"{context} must be an object")
        item = {}
        for field in ("id", "image", "label"):
            if not isinstance(record.get(field), str):
                raise ValueError(f"{context}.{field} must be a string")
            item[field] = record[field]
        context += f" (id={item['id']!r})"
        if item["id"] in seen_ids:
            raise ValueError(f"{context}.id is duplicated in {name}")
        seen_ids.add(item["id"])
        item["box"] = list(validate_box(record.get("box"), f"{context}.box"))
        if name == "predictions":
            item["confidence"] = validate_threshold(
                record.get("confidence"), f"{context}.confidence"
            )
        validated.append(item)
    return validated


def validate_dataset(data: object) -> dict:
    """Validate JSON-shaped input and return fresh canonical detection records."""
    if not isinstance(data, dict):
        raise ValueError("input must be an object with ground_truth and predictions arrays")
    return {
        "ground_truth": _validate_records(data.get("ground_truth"), "ground_truth"),
        "predictions": _validate_records(data.get("predictions"), "predictions"),
    }


def evaluate(
    ground_truth: list[dict],
    predictions: list[dict],
    confidence_threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> EvaluationResult:
    """Greedily match predictions to unused references of the same image/class.

    Confidence ties use ascending prediction ID. Equal-IoU references use
    ascending reference ID. A metric with a zero denominator is reported as 0.
    """
    confidence_threshold = validate_threshold(confidence_threshold, "confidence_threshold")
    iou_threshold = validate_threshold(iou_threshold, "iou_threshold", allow_zero=False)
    data = validate_dataset({"ground_truth": ground_truth, "predictions": predictions})
    references = defaultdict(list)
    for reference in sorted(data["ground_truth"], key=lambda record: record["id"]):
        references[(reference["image"], reference["label"])].append(reference)
    retained = sorted(
        (record for record in data["predictions"] if record["confidence"] >= confidence_threshold),
        key=lambda record: (-record["confidence"], record["id"]),
    )

    used_references = set()
    for prediction in retained:
        best_reference = None
        best_iou = -1.0
        for reference in references[(prediction["image"], prediction["label"])]:
            if reference["id"] in used_references:
                continue
            overlap = intersection_over_union(prediction["box"], reference["box"])
            if overlap > best_iou:
                best_iou = overlap
                best_reference = reference
        if best_reference is not None and best_iou >= iou_threshold:
            used_references.add(best_reference["id"])

    tp = len(used_references)
    fp = len(retained) - tp
    fn = len(data["ground_truth"]) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return EvaluationResult(confidence_threshold, iou_threshold, tp, fp, fn, precision, recall)
