"""Evaluate detection JSON and export a confidence sweep without a display."""

import argparse
import csv
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .evaluator import EvaluationResult, evaluate, validate_dataset, validate_threshold


def load_detections(path: str | Path) -> dict:
    """Read the shared detection format, with a path in every loading error."""
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as source:
            return validate_dataset(json.load(source))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def evaluate_sweep(
    ground_truth: list[dict], predictions: list[dict], iou_threshold: float = 0.5
) -> list[EvaluationResult]:
    """Evaluate 21 rounded confidence cutoffs, keeping the IoU cutoff fixed."""
    import numpy as np

    iou_threshold = validate_threshold(iou_threshold, "iou_threshold", allow_zero=False)
    return [
        evaluate(ground_truth, predictions, float(cutoff), iou_threshold)
        for cutoff in np.round(np.linspace(0.0, 1.0, 21), 2)
    ]


def _save_chart(results: list[EvaluationResult], path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    thresholds = [result.confidence_threshold for result in results]
    axes.plot(thresholds, [result.precision for result in results], marker="o", label="Precision")
    axes.plot(thresholds, [result.recall for result in results], marker="s", label="Recall")
    axes.set(
        xlabel="Confidence threshold",
        ylabel="Metric value",
        xlim=(0, 1),
        ylim=(0, 1),
        title=f"Detection metrics at IoU threshold {results[0].iou_threshold:g}",
    )
    axes.grid(alpha=0.25)
    axes.legend()
    figure.savefig(path, dpi=160)


def publish_files(staging_dir: Path, output_dir: Path, filenames: list[str]) -> None:
    """Publish staged artifacts, restoring previous files if a replacement fails."""
    for name in filenames:
        source = staging_dir / name
        destination = output_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"{source}: staged report file is missing")
        if destination.is_dir():
            raise IsADirectoryError(f"{destination}: expected a report file, found a directory")
        if destination.exists() and not destination.is_file():
            raise OSError(f"{destination}: expected a regular report file")

    backup_dir = staging_dir / ".previous"
    backup_dir.mkdir()
    for name in filenames:
        destination = output_dir / name
        if destination.exists() or destination.is_symlink():
            shutil.copy2(destination, backup_dir / name, follow_symlinks=False)

    published = []
    try:
        for name in filenames:
            (staging_dir / name).replace(output_dir / name)
            published.append(name)
    except OSError:
        for name in reversed(published):
            backup = backup_dir / name
            if backup.exists() or backup.is_symlink():
                backup.replace(output_dir / name)
            else:
                (output_dir / name).unlink(missing_ok=True)
        raise


def export_report(
    ground_truth: list[dict],
    predictions: list[dict],
    output_dir: str | Path,
    iou_threshold: float = 0.5,
) -> list[EvaluationResult]:
    """Save CSV and PNG through temporary files so failed renders leave no partial file."""
    results = evaluate_sweep(ground_truth, predictions, iou_threshold)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".report-", dir=output_dir) as temporary:
        temporary = Path(temporary)
        csv_path = temporary / "confidence_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=list(asdict(results[0])))
            writer.writeheader()
            writer.writerows(asdict(result) for result in results)
        chart_path = temporary / "precision_recall_vs_confidence.png"
        _save_chart(results, chart_path)
        publish_files(temporary, output_dir, [csv_path.name, chart_path.name])
    return results


def print_result(result: EvaluationResult) -> None:
    print(f"Confidence threshold = {result.confidence_threshold:.2f}")
    print(f"IoU threshold = {result.iou_threshold:.2f}")
    print(f"TP={result.tp}, FP={result.fp}, FN={result.fn}")
    print(f"Precision={result.precision:.4f}")
    print(f"Recall={result.recall:.4f}")


def _confidence(value: str) -> float:
    try:
        return validate_threshold(float(value), "confidence threshold")
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _iou(value: str) -> float:
    try:
        return validate_threshold(float(value), "IoU threshold", allow_zero=False)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with ground_truth and predictions arrays")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--confidence-threshold", type=_confidence, default=0.5)
    mode.add_argument("--sweep", action="store_true", help="Export all 21 confidence cutoffs")
    parser.add_argument("--iou-threshold", type=_iou, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    arguments = parser.parse_args(argv)
    try:
        data = load_detections(arguments.input)
        ground_truth, predictions = data["ground_truth"], data["predictions"]
        if arguments.sweep:
            results = export_report(ground_truth, predictions, arguments.output_dir, arguments.iou_threshold)
            print(f"Saved {len(results)} confidence cutoffs to {arguments.output_dir}")
        else:
            print_result(evaluate(ground_truth, predictions, arguments.confidence_threshold, arguments.iou_threshold))
    except ImportError as error:
        parser.error(f"Missing evaluator dependency ({error}). Install with python -m pip install -r requirements.txt")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
