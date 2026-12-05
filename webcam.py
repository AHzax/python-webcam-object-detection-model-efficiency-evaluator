"""Show live YOLO detections. Press S to save the displayed image, Q to quit."""

from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "yolo11n.pt"
DEVICE = "cpu"
CAMERA = 0
CONFIDENCE_THRESHOLD = 0.25
CAPTURE_DIR = ROOT / "captures"
WINDOW = "YOLO webcam - S saves, Q quits"


def main():
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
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
                path = CAPTURE_DIR / f"{datetime.now():%Y%m%d-%H%M%S-%f}.png"
                if not cv2.imwrite(str(path), annotated):
                    raise OSError(f"Could not save {path}")
                print(f"Saved {path}")
            if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
