"""Measure a complete Qt player run in a fresh process, then paused seeks.

Presentation here means a Qt pixmap submission or observed widget paint event.
The monitor refresh and hardware audio clock remain outside this measurement.
"""

from __future__ import annotations

import time
SCRIPT_STARTED = time.perf_counter()

import argparse
import json
import os
from pathlib import Path
import platform
import sys

# Parse before importing Qt so the platform choice applies to its initialization.
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("file", type=Path)
parser.add_argument("--baseline", type=Path)
parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
parser.add_argument("--base-only", action="store_true")
parser.add_argument("--platform", choices=("offscreen", "windows"), default="offscreen")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
os.environ["QT_QPA_PLATFORM"] = args.platform
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import psutil
import torch
from PySide6.QtCore import QEvent, QObject, QTimer, Qt, qVersion
from PySide6.QtGui import QKeyEvent
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import QApplication
from threadpoolctl import threadpool_limits

from scripts.benchmark_matched_size import save_json
from scripts.play_hybrid_mvp import HybridWindow
from scripts.verify_hybrid_mvp import file_hash


class PaintObserver(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.events = []

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Paint and self.window.current_index >= 0:
            self.events.append({"frame": self.window.current_index, "seconds": time.perf_counter() - SCRIPT_STARTED,
                                "phase": self.window.phase})
        return False


class MeasuredWindow(HybridWindow):
    def __init__(self):
        self.phase = "playback"
        self.presentations = []
        self.seeks = []
        self.seek_request = None
        self.seeks_issued = 0
        self.failure = None
        self.natural_end = None
        self.first_frame_at = None
        self.max_rss = 0
        self.close_ms = None
        self.process = psutil.Process()
        self.construct_started = time.perf_counter()
        super().__init__(args.file, args.base_only, args.baseline, device=args.device)
        self.construct_seconds = time.perf_counter() - self.construct_started
        self.paint_observer = PaintObserver(self)
        self.canvas.installEventFilter(self.paint_observer)
        self.watch = QTimer(self)
        self.watch.setInterval(20)
        self.watch.timeout.connect(self.observe)
        self.watch.start()

    def _present(self, index, rgb, reference_rgb=None):
        started = time.perf_counter()
        super()._present(index, rgb, reference_rgb)
        now = time.perf_counter()
        if self.first_frame_at is None:
            self.first_frame_at = now
        self.presentations.append({"frame": index, "seconds": now - SCRIPT_STARTED, "phase": self.phase,
                                   "submit_ms": (now - started) * 1000,
                                   "audio_position_ms": self.audio.position(),
                                   "frame_timestamp_ms": (self.video_start_seconds + index / self.fps) * 1000})
        if self.seek_request is not None:
            target, requested = self.seek_request
            if index != target:
                self.failure = f"Seek presented frame {index}, expected {target}"
                return
            self.seeks.append({"frame": index, "response_ms": (now - requested) * 1000})
            self.seek_request = None
            QTimer.singleShot(50, self.issue_seek)

    def issue_seek(self):
        if self.seeks_issued == 3:
            self.phase = "complete"
            self.watch.stop()
            QApplication.instance().quit()
            return
        key = (Qt.Key_Left, Qt.Key_Right, Qt.Key_Left)[self.seeks_issued]
        delta = -5 if key == Qt.Key_Left else 5
        target = max(0, min(self.video["frames"] - 1, self.current_index + round(delta * self.fps)))
        self.seek_request = (target, time.perf_counter())
        self.seeks_issued += 1
        self.keyPressEvent(QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier))

    def observe(self):
        self.max_rss = max(self.max_rss, self.process.memory_info().rss)
        if self.decoder.error:
            self.failure = self.decoder.error
        if self.audio.error() != QMediaPlayer.NoError:
            self.failure = self.audio.errorString()
        if time.perf_counter() - SCRIPT_STARTED > self.video_start_seconds + self.video["frames"] / self.fps + 90:
            self.failure = "Player session exceeded its completion timeout"
        if self.seek_request is not None and time.perf_counter() - self.seek_request[1] > 15:
            self.failure = "Paused seek exceeded 15 seconds"
        if self.failure:
            self.watch.stop()
            QApplication.instance().quit()
        elif self.phase == "playback" and not self.playing and self.current_index == self.video["frames"] - 1:
            self.natural_end = time.perf_counter()
            self.phase = "seeking"
            QTimer.singleShot(50, self.issue_seek)

    def closeEvent(self, event):
        started = time.perf_counter()
        self.watch.stop()
        super().closeEvent(event)
        self.close_ms = (time.perf_counter() - started) * 1000


def run():
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    if args.device != "cpu" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    app = QApplication([])
    with threadpool_limits(limits=4):
        window = MeasuredWindow()
        window.resize(1280, 720)
        window.show()
        try:
            app.exec()
        finally:
            window.close()
            app.processEvents()
    frames = [row for row in window.presentations if row["phase"] == "playback"]
    unique = {row["frame"] for row in frames}
    paint_frames = {row["frame"] for row in window.paint_observer.events if row["phase"] == "playback"}
    submit = [row["submit_ms"] for row in frames]
    intervals = np.diff([row["seconds"] for row in frames]) * 1000
    audio_offsets = [row["audio_position_ms"] - row["frame_timestamp_ms"] for row in frames if row["audio_position_ms"] > 0]
    memory = psutil.Process().memory_info()
    result = {"complete": window.phase == "complete" and window.failure is None,
              "error": window.failure, "archive": str(args.file.resolve()), "archive_sha256": file_hash(args.file),
              "baseline": None if args.baseline is None else str(args.baseline.resolve()),
              "geometry": window.video, "base_only": args.base_only, "neural_device": str(window.device),
              "model_present": window.model is not None, "platform": args.platform,
              "script_entry_to_first_submission_ms": None if window.first_frame_at is None else (window.first_frame_at - SCRIPT_STARTED) * 1000,
              "window_construction_ms": window.construct_seconds * 1000,
              "playback_wall_seconds": None if window.natural_end is None else window.natural_end - window.construct_started,
              "source_frames": window.video["frames"], "unique_submitted_frames": len(unique),
              "video_start_seconds": window.video_start_seconds,
              "first_frame_delay_from_clock_ms": None if window.first_frame_at is None else (window.first_frame_at - window.playback_clock_started_at) * 1000,
              "unsubmitted_frames": window.video["frames"] - len(unique), "unique_widget_paint_frames": len(paint_frames),
              "first_submitted_frame": None if not frames else frames[0]["frame"],
              "last_submitted_frame": None if not frames else frames[-1]["frame"],
              "submit_ms_p50": None if not submit else float(np.percentile(submit, 50)),
              "submit_ms_p95": None if not submit else float(np.percentile(submit, 95)),
              "presentation_interval_ms_p95": None if not len(intervals) else float(np.percentile(intervals, 95)),
              "audio_position_minus_frame_pts_ms_p50": None if not audio_offsets else float(np.percentile(audio_offsets, 50)),
              "audio_position_minus_frame_pts_ms_p95": None if not audio_offsets else float(np.percentile(audio_offsets, 95)),
              "seeks": window.seeks, "close_ms": window.close_ms, "worker_stopped": not window.decoder.is_alive(),
              "sampled_peak_rss_bytes": window.max_rss, "process_peak_working_set_bytes": getattr(memory, "peak_wset", None),
              "torch_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if window.device.type == "cuda" else 0,
              "events": window.presentations, "paint_events": window.paint_observer.events,
              "environment": {"python": platform.python_version(), "platform": platform.platform(), "qt": qVersion(),
                              "torch": torch.__version__, "opencv": cv2.__version__, "psutil": psutil.__version__,
                              "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None},
              "scope": "Fresh process, OS file cache uncontrolled; Qt submissions/paint events include scaling, GUI event loop and audio playback when present; offscreen mode excludes monitor presentation; audio position is a player-clock estimate; memory samples every 20 ms and process peak working set; CUDA memory is PyTorch allocations only"}
    save_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key not in ("events", "paint_events", "environment")}, indent=2))
    if not result["complete"] or not result["worker_stopped"]:
        raise RuntimeError("Player session failed; inspect its saved receipt")


if __name__ == "__main__":
    run()
