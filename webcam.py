"""Show live YOLO detections. Press S to save the displayed result, Q to quit."""

import json
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "yolo11n.pt"
DEVICE = "cpu"
CAMERA = 0
CONFIDENCE_THRESHOLD = 0.25
CAPTURE_DIR = ROOT / "captures"
WINDOW = "YOLO webcam - S saves, Q quits"


def save_capture(frame, result, annotated):
    """Save this frame and its existing predictions without running YOLO again."""
    folder = CAPTURE_DIR / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    for filename, image in (("original.png", frame), ("annotated.jpg", annotated)):
        if not cv2.imwrite(str(folder / filename), image):
            raise OSError(f"Could not save {folder / filename}")

    predictions = []
    for index, box in enumerate(result.boxes):
        predictions.append({
            "id": f"p{index}",
            "image": "original.png",
            "label": result.names[int(box.cls.item())],
            "box": box.xyxy[0].cpu().tolist(),
            "confidence": float(box.conf.item()),
        })
    (folder / "predictions.json").write_text(
        json.dumps({"predictions": predictions}, indent=2) + "\n", encoding="utf-8"
    )

    figure, axes = plt.subplots(figsize=(7, 4), layout="constrained")
    if predictions:
        scores = [record["confidence"] for record in predictions]
        labels = [record["label"] for record in predictions]
        axes.barh(range(len(scores)), scores, tick_label=labels)
        axes.invert_yaxis()
    else:
        axes.text(0.5, 0.5, "No detections", ha="center", va="center")
        axes.set_yticks([])
    axes.set(xlim=(0, 1), xlabel="Model confidence")
    try:
        figure.savefig(folder / "chart.png")
    finally:
        plt.close(figure)
    print(f"Saved {len(predictions)} detections to {folder}")
    return folder


def main():
    detector = YOLO(str(MODEL))
    camera = cv2.VideoCapture(CAMERA)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {CAMERA}")
        while True:
            success, frame = camera.read()
            if not success or frame is None:
                raise RuntimeError(f"Could not read a frame from camera {CAMERA}")
            result = detector.predict(
                source=frame.copy(), conf=CONFIDENCE_THRESHOLD,
                device=DEVICE, verbose=False,
            )[0]
            annotated = result.plot()
            cv2.imshow(WINDOW, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("s"), ord("S")):
                save_capture(frame, result, annotated)
            if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
