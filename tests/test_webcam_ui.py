"""Check desktop camera work without opening a real camera or GUI."""

import contextlib
import io
from pathlib import Path
import queue
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from detection_eval.webcam_ui import CameraWorker, CaptureWindow
from detection_eval.webcam_style import render_workspace


class CameraWorkerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.capture_dir = Path(self.directory.name) / "captures"
        self.worker = CameraWorker(3, "model.pt", "cpu", 0.25, self.capture_dir, None)
        self.original = np.full((12, 20, 3), 40, dtype=np.uint8)
        self.annotated = np.full((12, 20, 3), 80, dtype=np.uint8)
        self.capture = Mock()
        self.capture.isOpened.return_value = True
        self.capture.read.return_value = (True, self.original)
        self.cv2 = Mock()
        self.cv2.VideoCapture.return_value = self.capture
        self.cv2.imwrite.return_value = True
        self.result = Mock()
        self.result.plot.return_value = self.annotated
        self.detector = Mock()
        self.detector.predict.side_effect = self.stop_after_live_frame

    def stop_after_live_frame(self, **options):
        self.worker.stop.set()
        return [self.result]

    def run_worker(self, process_capture=None):
        with patch("detection_eval.vision._opencv", return_value=self.cv2), patch(
            "detection_eval.vision._load_model", return_value=self.detector
        ), patch("detection_eval.capture_reports.process_capture", process_capture or Mock()):
            self.worker.run()

    def events(self):
        events = []
        while True:
            try:
                events.append(self.worker.events.get_nowait())
            except queue.Empty:
                return events

    def test_live_frame_uses_original_copy_and_releases_camera_on_stop(self):
        self.worker.frames.put(("old original", "old annotated"))

        self.run_worker()

        self.capture.release.assert_called_once()
        frame, annotated = self.worker.frames.get_nowait()
        self.assertIs(frame, self.original)
        self.assertIs(annotated, self.annotated)
        self.assertTrue(self.worker.frames.empty())
        source = self.detector.predict.call_args.kwargs["source"]
        self.assertIsNot(source, self.original)
        np.testing.assert_array_equal(source, self.original)
        self.assertEqual(self.detector.predict.call_args.kwargs["conf"], 0.25)
        self.result.plot.assert_called_once()
        self.assertTrue(self.result.plot.call_args.kwargs["labels"])
        self.assertTrue(self.result.plot.call_args.kwargs["conf"])
        self.assertEqual(self.events(), [("ready", None)])

    def test_open_failure_identifies_camera_and_releases_it(self):
        self.capture.isOpened.return_value = False

        self.run_worker()

        self.capture.release.assert_called_once()
        kind, message = self.events()[0]
        self.assertEqual(kind, "camera_error")
        self.assertRegex(message, "Camera 3.*open")
        self.detector.predict.assert_not_called()

    def test_read_failure_releases_camera_and_reports_error(self):
        self.capture.read.return_value = (False, None)

        self.run_worker()

        self.capture.release.assert_called_once()
        self.assertEqual(self.events()[-1], ("camera_error", "Camera 3: failed to read a frame"))

    def test_inference_failure_releases_camera_and_reports_error(self):
        self.detector.predict.side_effect = RuntimeError("inference failed")

        self.run_worker()

        self.capture.release.assert_called_once()
        self.assertEqual(self.events()[1], ("camera_error", "inference failed"))

    def test_stop_before_camera_open_avoids_opening_device(self):
        self.worker.stop.set()

        self.run_worker()

        self.cv2.VideoCapture.assert_not_called()
        self.capture.release.assert_not_called()
        self.assertEqual(self.events(), [])

    def test_save_preserves_original_uses_unique_names_and_announces_paths(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            first = self.worker._save(self.cv2, self.original)
            second = self.worker._save(self.cv2, self.original)

        self.assertNotEqual(first, second)
        self.assertEqual(first.parent, self.capture_dir)
        self.assertEqual(first.suffix, ".png")
        for call in self.cv2.imwrite.call_args_list:
            self.assertIs(call.args[1], self.original)
        self.assertEqual(self.events(), [("saved", first), ("saved", second)])
        self.assertIn(str(first), output.getvalue())
        np.testing.assert_array_equal(self.original, np.full((12, 20, 3), 40, dtype=np.uint8))

    def test_failed_save_does_not_announce_success(self):
        self.cv2.imwrite.return_value = False

        with self.assertRaisesRegex(OSError, "failed to save"):
            self.worker._save(self.cv2, self.original)

        self.assertEqual(self.events(), [])

    def test_report_failure_keeps_worker_available_for_live_frames(self):
        self.worker.commands.put(("analyze", self.capture_dir / "existing.png"))
        process = Mock(side_effect=ValueError("invalid reference labels"))

        self.run_worker(process_capture=process)

        self.assertEqual(self.events(), [("ready", None), ("processing_error", "invalid reference labels")])
        self.assertFalse(self.worker.frames.empty())
        self.detector.predict.assert_called_once()
        self.capture.release.assert_called_once()

    def test_initial_exposure_frames_are_discarded_before_live_publication(self):
        warming = [np.full((12, 20, 3), value, dtype=np.uint8) for value in (0, 1, 2)]
        self.capture.read.side_effect = [(True, frame) for frame in [*warming, self.original]]

        self.run_worker()

        self.detector.predict.assert_called_once()
        np.testing.assert_array_equal(self.detector.predict.call_args.kwargs["source"], self.original)
        published, annotated = self.worker.frames.get_nowait()
        self.assertIs(published, self.original)
        self.assertTrue(self.worker.frames.empty())
        self.cv2.imwrite.assert_not_called()
        self.capture.release.assert_called_once()

    def test_save_command_processes_the_same_capture_and_emits_report(self):
        self.worker.commands.put(("save", self.original))
        report = Mock()
        process = Mock(return_value=report)

        with contextlib.redirect_stdout(io.StringIO()):
            self.run_worker(process_capture=process)

        events = self.events()
        self.assertEqual([kind for kind, payload in events], ["ready", "saved", "report"])
        self.assertEqual(process.call_args.args[0], events[1][1])
        self.assertIs(process.call_args.args[1], self.detector)
        self.assertIs(events[2][1], report)
        self.assertIs(self.cv2.imwrite.call_args.args[1], self.original)
        self.capture.release.assert_called_once()


class CaptureWindowCallbackTests(unittest.TestCase):
    def setUp(self):
        self.window = object.__new__(CaptureWindow)
        self.window.closing = False
        self.window.busy = False
        self.window.awaiting_save = False
        self.window.camera_failed = False
        self.window.selected = None
        self.window.last_frame = np.zeros((12, 20, 3), dtype=np.uint8)
        self.window.worker = SimpleNamespace(
            events=queue.Queue(), frames=queue.Queue(maxsize=1), commands=queue.Queue()
        )
        self.window.root = Mock()
        self.window.status = Mock()
        self.window.Image = Mock()
        self.window._paint = Mock()

    def test_camera_failure_keeps_save_disabled_despite_a_queued_frame(self):
        self.window.worker.events.put(("camera_error", "Camera disconnected"))
        frame = self.window.last_frame.copy()
        self.window.worker.frames.put((frame, frame.copy()))

        self.window._poll()
        self.window.save()

        self.assertFalse(self.window._can_save())
        self.assertTrue(self.window.worker.commands.empty())
        self.assertTrue(self.window.camera_failed)
        self.window.Image.fromarray.assert_not_called()
        self.window._paint.assert_called_once()

    def test_saving_during_capture_review_does_not_save_an_unseen_live_frame(self):
        self.window.selected = Path("reviewed-capture.png")

        self.window.save()

        self.assertTrue(self.window.worker.commands.empty())
        self.assertFalse(self.window.busy)
        self.window._paint.assert_not_called()

    def test_overlay_clicks_route_to_save_live_benchmark_and_capture(self):
        path = Path("capture.png")
        self.window.regions = {
            "save": (10, 10, 100, 50),
            "live": (110, 10, 200, 50),
            "benchmark": (210, 10, 300, 50),
            "captures": [(path, (10, 70, 100, 130))],
        }
        self.window.save = Mock()
        self.window.live = Mock()
        self.window._show_benchmark = Mock()
        self.window.select = Mock()

        for x, y in ((50, 30), (150, 30), (250, 30), (50, 100), (500, 500)):
            self.window._click(SimpleNamespace(x=x, y=y))

        self.window.save.assert_called_once_with()
        self.window.live.assert_called_once_with()
        self.window._show_benchmark.assert_called_once_with()
        self.window.select.assert_called_once_with(path)


class WorkspaceRenderingTests(unittest.TestCase):
    def test_camera_fills_canvas_and_overlay_hit_regions_stay_inside_it(self):
        color = (63, 94, 125)
        background = Image.new("RGB", (640, 480), color)
        gallery = [
            (Path(f"capture-{index}.png"), Image.new("RGB", (160, 90), color), f"Capture {index}")
            for index in range(8)
        ]
        state = {"gallery": gallery, "selected": gallery[0][0], "can_save": False}

        for size in ((1080, 740), (1380, 900)):
            with self.subTest(size=size):
                image, regions = render_workspace(background, size, state)

                self.assertEqual(image.size, size)
                self.assertEqual(image.getpixel((450, 250)), color)
                rectangles = [regions[name] for name in ("save", "live", "benchmark", "gallery")]
                rectangles.extend(rectangle for path, rectangle in regions["captures"])
                for x1, y1, x2, y2 in rectangles:
                    self.assertTrue(0 <= x1 < x2 <= size[0])
                    self.assertTrue(0 <= y1 < y2 <= size[1])
                self.assertEqual(len(regions["captures"]), min(len(gallery), regions["visible_count"]))


if __name__ == "__main__":
    unittest.main()
