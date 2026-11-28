"""Native webcam workspace with capture history and embedded analysis."""

from __future__ import annotations

import csv
import json
import queue
import signal
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class CameraWorker(threading.Thread):
    """Own the camera and detector so all inference runs sequentially."""

    def __init__(self, camera, model, device, confidence, capture_dir, labels_dir):
        super().__init__(daemon=True)
        self.camera = camera
        self.model = model
        self.device = device
        self.confidence = confidence
        self.capture_dir = Path(capture_dir)
        self.labels_dir = labels_dir
        self.frames = queue.Queue(maxsize=1)
        self.events = queue.Queue()
        self.commands = queue.Queue()
        self.stop = threading.Event()

    def run(self):
        from .capture_reports import process_capture
        from .vision import _load_model, _opencv

        capture = None
        try:
            cv2 = _opencv()
            detector = _load_model(self.model)
            if self.stop.is_set():
                return
            capture = cv2.VideoCapture(self.camera)
            if not capture.isOpened():
                raise RuntimeError(f"Camera {self.camera}: could not open device. Check camera permission and device index")
            # Let camera exposure settle before a frame can be displayed or saved.
            for _ in range(3):
                if self.stop.is_set():
                    return
                success, frame = capture.read()
                if not success or frame is None:
                    raise RuntimeError(f"Camera {self.camera}: failed to read a frame")
            self.events.put(("ready", None))
            while not self.stop.is_set():
                try:
                    action, payload = self.commands.get_nowait()
                except queue.Empty:
                    action = None
                if action is not None:
                    try:
                        path = Path(payload) if action == "analyze" else self._save(cv2, payload)
                        report = process_capture(
                            path, detector, self.device, self.confidence, self.labels_dir
                        )
                        self.events.put(("report", report))
                    except Exception as error:
                        self.events.put(("processing_error", str(error)))
                    continue
                success, frame = capture.read()
                if not success or frame is None:
                    raise RuntimeError(f"Camera {self.camera}: failed to read a frame")
                result = detector.predict(
                    source=frame.copy(), conf=self.confidence, device=self.device, verbose=False
                )[0]
                annotated = result.plot(labels=True, conf=True, line_width=2)
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                self.frames.put_nowait((frame, annotated))
        except Exception as error:
            self.events.put(("camera_error", str(error)))
        finally:
            if capture is not None:
                capture.release()

    def _save(self, cv2, frame):
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = self.capture_dir / f"frame-{timestamp}-{uuid4().hex}.png"
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"{path}: failed to save camera frame")
        print(f"Saved {path}", flush=True)
        self.events.put(("saved", path))
        return path


class CaptureWindow:
    """Display the full camera frame with floating capture and chart controls."""

    BLUE = "#6688FF"

    def __init__(self, root, worker, report_dir):
        import tkinter as tk
        from PIL import Image, ImageOps, ImageTk

        self.Image, self.ImageOps, self.ImageTk = Image, ImageOps, ImageTk
        self.root, self.worker = root, worker
        self.report_dir = Path(report_dir)
        self.last_frame = None
        self.selected = None
        self.busy = self.awaiting_save = self.closing = self.camera_failed = False
        self.report_cache = {}
        self.thumbnail_cache = {}
        self.gallery = []
        self.gallery_offset = 0
        self.preview_source = self.chart_source = self.photo = None
        self.regions = {}
        self.status = tk.StringVar(value="Starting camera and model…")
        self.view_title = tk.StringVar(value="Live camera")
        self.analysis_title = tk.StringVar(value="Capture analysis")
        self.summary = tk.StringVar(value="Save a frame to see its detection scores.")
        self.analysis_note = tk.StringVar(value="Reference labels enable precision and recall.")

        root.title("Object Detection Evaluator")
        width = min(1440, root.winfo_screenwidth() - 60)
        height = round(width * 9 / 16)
        if height > root.winfo_screenheight() - 100:
            height = root.winfo_screenheight() - 100
            width = round(height * 16 / 9)
        root.geometry(f"{width}x{height}")
        root.minsize(1080, 608)
        root.configure(bg="#111522")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<KeyPress-s>", lambda event: self.save())
        root.bind("<KeyPress-q>", lambda event: self.close())
        root.bind("<Escape>", lambda event: self.live())
        self.canvas = tk.Canvas(root, bg="#111522", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.image_item = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", lambda event: self._paint())
        self.canvas.bind("<Button-1>", self._click)
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<MouseWheel>", self._scroll)
        self.canvas.bind("<Button-4>", self._scroll)
        self.canvas.bind("<Button-5>", self._scroll)
        self._refresh_gallery()
        self._show_benchmark(initial=True)
        self.worker.start()
        self.poll_job = root.after(30, self._poll)

    def _refresh_gallery(self):
        self.gallery = []
        paths = sorted(self.worker.capture_dir.glob("*.png"), key=lambda path: path.stat().st_mtime, reverse=True)
        for path in paths:
            try:
                if path not in self.thumbnail_cache:
                    with self.Image.open(path) as image:
                        self.thumbnail_cache[path] = self.ImageOps.fit(image.convert("RGB"), (320, 180))
                caption = datetime.fromtimestamp(path.stat().st_mtime).strftime("%d %b · %H:%M:%S")
                self.gallery.append((path, self.thumbnail_cache[path], caption))
            except (OSError, ValueError):
                continue

    def _can_save(self):
        return self.last_frame is not None and not (
            self.busy or self.closing or self.camera_failed or self.selected is not None
        )

    def _paint(self):
        from .webcam_style import render_workspace

        if self.closing or self.canvas.winfo_width() < 10:
            return
        state = {
            "title": self.view_title.get(), "status": self.status.get(),
            "model": Path(self.worker.model).name, "device": self.worker.device,
            "busy": self.busy, "can_save": self._can_save(), "selected": self.selected,
            "gallery": self.gallery, "gallery_offset": self.gallery_offset,
            "chart": self.chart_source, "chart_title": self.analysis_title.get(),
            "summary": self.summary.get(), "note": self.analysis_note.get(),
            "camera_failed": self.camera_failed,
        }
        image, self.regions = render_workspace(
            self.preview_source, (self.canvas.winfo_width(), self.canvas.winfo_height()), state
        )
        self.photo = self.ImageTk.PhotoImage(image)
        self.canvas.itemconfigure(self.image_item, image=self.photo)

    @staticmethod
    def _contains(rectangle, x, y):
        return rectangle is not None and rectangle[0] <= x <= rectangle[2] and rectangle[1] <= y <= rectangle[3]

    def _click(self, event):
        for name, action in (("save", self.save), ("live", self.live), ("benchmark", self._show_benchmark)):
            if self._contains(self.regions.get(name), event.x, event.y):
                action()
                self._paint()
                return
        for path, rectangle in self.regions.get("captures", []):
            if self._contains(rectangle, event.x, event.y):
                self.select(path)
                return

    def _hover(self, event):
        rectangles = [self.regions.get(name) for name in ("save", "live", "benchmark")]
        rectangles.extend(rectangle for path, rectangle in self.regions.get("captures", []))
        cursor = "hand2" if any(self._contains(rectangle, event.x, event.y) for rectangle in rectangles) else ""
        self.canvas.configure(cursor=cursor)

    def _scroll(self, event):
        if not self._contains(self.regions.get("gallery"), event.x, event.y):
            return
        forward = getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0
        maximum = max(0, len(self.gallery) - self.regions.get("visible_count", 1))
        self.gallery_offset = max(0, min(maximum, self.gallery_offset + (1 if forward else -1)))
        self._paint()

    def save(self):
        if not self._can_save():
            return
        self.busy = self.awaiting_save = True
        self.status.set("Saving frame and processing detections…")
        self.worker.commands.put(("save", self.last_frame.copy()))
        self._paint()

    def select(self, path):
        if self.busy or self.closing:
            return
        try:
            with self.Image.open(path) as image:
                self.preview_source = image.convert("RGB")
            captured_at = datetime.fromtimestamp(path.stat().st_mtime).strftime("%H:%M:%S")
        except (OSError, ValueError) as error:
            self.status.set(f"Could not open capture: {error}")
            self._paint()
            return
        self.selected = path
        self.view_title.set("Saved capture · " + captured_at)
        if path in self.report_cache:
            self._show_report(self.report_cache[path])
        elif self.camera_failed:
            self.status.set("Restart the workspace to process this capture.")
        else:
            self.busy = True
            self.status.set("Processing selected capture…")
            self._clear_analysis()
            self.worker.commands.put(("analyze", path))
        self._paint()

    def live(self):
        self.selected = None
        self.awaiting_save = False
        self.view_title.set("Live camera")
        if not self.busy and not self.camera_failed:
            self.status.set("S to save · Q to close")
        self._paint()

    def _clear_analysis(self):
        self.analysis_title.set("Processing capture…")
        self.summary.set("Preparing detections and chart")
        self.analysis_note.set("Your original frame has been saved.")
        self.chart_source = None

    def _show_report(self, report):
        if self.selected is not None:
            with self.Image.open(report.annotated_path) as image:
                self.preview_source = image.convert("RGB")
        with self.Image.open(report.chart_path) as image:
            self.chart_source = image.convert("RGB")
        captured_at = datetime.fromtimestamp(report.path.stat().st_mtime).strftime("%H:%M:%S")
        self.analysis_title.set(f"{report.chart_title} · {captured_at}")
        visible = [record for record in report.predictions if record["confidence"] >= report.confidence_threshold]
        self.summary.set(f"{len(visible)} detections · Cutoff {report.confidence_threshold:.2f} · {report.processing_ms:.0f} ms")
        if report.evaluation is not None:
            result = report.evaluation
            self.summary.set(f"TP {result.tp} · FP {result.fp} · FN {result.fn} · Precision {result.precision:.1%} · Recall {result.recall:.1%}")
            self.chart_source = self._sweep_image(report.chart_path.parent / "confidence_metrics.csv")
        self.analysis_note.set(report.note)

    def _show_benchmark(self, initial=False):
        if not (self.report_dir / "precision_recall_vs_confidence.png").is_file():
            if not initial:
                self.status.set(f"Run a labeled-image benchmark to create a report in {self.report_dir}")
            return
        try:
            data = json.loads((self.report_dir / "detections.json").read_text(encoding="utf-8"))
            metadata = data.get("metadata", {})
            with (self.report_dir / "confidence_metrics.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.chart_source = self._sweep_image(self.report_dir / "confidence_metrics.csv")
            result = next(row for row in rows if float(row["confidence_threshold"]) == 0.5)
            self.analysis_title.set("Benchmark evaluation")
            self.summary.set(f"TP {result['tp']} · FP {result['fp']} · FN {result['fn']} · Precision {float(result['precision']):.1%} · Recall {float(result['recall']):.1%}")
            self.analysis_note.set(f"{metadata.get('image_count', '?')} labeled images · {self.report_dir} · IoU {float(result['iou_threshold']):.2f}")
        except (OSError, ValueError, KeyError, StopIteration) as error:
            self.status.set(f"Could not open benchmark report: {error}")

    def _sweep_image(self, path):
        import numpy as np
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        with path.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        figure = Figure(figsize=(8, 2.5), layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axes = figure.subplots()
        cutoffs = [float(row["confidence_threshold"]) for row in rows]
        axes.plot(cutoffs, [float(row["precision"]) for row in rows], color=self.BLUE, label="Precision", linewidth=2)
        axes.plot(cutoffs, [float(row["recall"]) for row in rows], color="#129D87", label="Recall", linewidth=2)
        axes.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence threshold")
        axes.tick_params(labelsize=9)
        axes.spines[["top", "right"]].set_visible(False)
        axes.grid(alpha=0.15)
        axes.legend(fontsize=9, loc="upper left")
        canvas.draw()
        return self.Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")

    def _poll(self):
        if self.closing:
            return
        dirty = False
        try:
            while True:
                kind, payload = self.worker.events.get_nowait()
                self._handle_event(kind, payload)
                dirty = True
        except queue.Empty:
            pass
        try:
            frame, annotated = self.worker.frames.get_nowait()
            if not self.camera_failed:
                self.last_frame = frame
                if self.selected is None:
                    self.preview_source = self.Image.fromarray(annotated[:, :, ::-1])
                    dirty = True
        except queue.Empty:
            pass
        if dirty:
            self._paint()
        self.poll_job = self.root.after(30, self._poll)

    def _handle_event(self, kind, payload):
        if kind == "ready":
            self.status.set("S to save · Q to close")
        elif kind == "saved":
            if self.awaiting_save:
                self._clear_analysis()
            self.gallery_offset = 0
            self._refresh_gallery()
        elif kind == "report":
            self.report_cache[payload.path] = payload
            self.busy = self.awaiting_save = False
            self.status.set("Capture saved and processed")
            if self.selected is None or self.selected == payload.path:
                self._show_report(payload)
        elif kind == "processing_error":
            self.busy = self.awaiting_save = False
            self.status.set(f"Processing failed: {payload}")
            self.analysis_title.set("Processing failed")
            self.analysis_note.set(str(payload))
            self.chart_source = None
        elif kind == "camera_error":
            self.camera_failed = True
            self.status.set(str(payload))

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.root.after_cancel(self.poll_job)
        self.worker.stop.set()
        self.status.set("Closing camera…")
        self._finish_close()

    def _finish_close(self):
        if self.worker.is_alive():
            self.root.after(50, self._finish_close)
        else:
            self.root.destroy()


def run_webcam(camera=0, model="yolo11n.pt", device="cpu", confidence_threshold=0.25,
               capture_dir="captures", labels_dir=None, report_dir="results/coco8"):
    try:
        import tkinter as tk
        from PIL import ImageTk  # Check the GUI bridge before starting the camera.
    except ImportError as error:
        raise RuntimeError("The webcam workspace needs Python with Tk support and Pillow. Install the vision requirements using a Python build with tkinter.") from error
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError(f"Could not open the webcam workspace: {error}") from error
    worker = CameraWorker(camera, model, device, confidence_threshold, capture_dir, labels_dir)
    previous_handler = None
    try:
        window = CaptureWindow(root, worker, report_dir)
        if threading.current_thread() is threading.main_thread():
            previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: window.close())
        root.mainloop()
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
        worker.stop.set()
        if worker.ident is not None:
            worker.join()
