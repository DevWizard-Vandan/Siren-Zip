"""Minimal direct viewer for the experimental hybrid .neura profile.

This is a reference player for SDR/Opus test material, not a VLC fork or a
validated low-latency playback implementation.
"""

from __future__ import annotations

import argparse
import hashlib
from fractions import Fraction
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import torch
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMainWindow, QSizePolicy, QVBoxLayout, QWidget

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hybrid.package import HybridReader, open_archive
from src.hybrid.media_capture import BT709_RGB, LEGACY_RGB, PyAVCapture


class FrameDecoder(threading.Thread):
    """Decode outside Qt with at most three queued reconstructed frames."""

    def __init__(self, reader: HybridReader, model, device: torch.device, baseline: Path | None = None, base_only: bool = False, decoder_backend: str = "pyav") -> None:
        super().__init__(name="hybrid-frame-decoder", daemon=True)
        self.reader, self.model, self.device = reader, model, device
        self.baseline = baseline
        self.base_only = base_only
        self.decoder_backend = decoder_backend
        self.frames = queue.Queue(maxsize=3)
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.generation = 0
        self.seek_index = 0
        self.minimum_index = 0
        self.error = None

    def seek(self, index: int) -> int:
        with self.lock:
            self.generation += 1
            self.seek_index = self.minimum_index = index
            generation = self.generation
            # Keep the new generation from starting until old queued frames
            # have been drained. A late old-generation frame is filtered by Qt.
            while True:
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    return generation

    def advance_to(self, index: int) -> None:
        with self.lock:
            self.minimum_index = index

    def run(self) -> None:
        capture = None
        reference = None
        try:
            video = self.reader.manifest["video"]
            fps = Fraction(video["fps_num"], video["fps_den"])
            rgb_contract = getattr(self.reader, "rgb_contract", LEGACY_RGB)
            if rgb_contract == BT709_RGB and self.decoder_backend != "pyav":
                raise ValueError("This BT.709 archive requires --decoder pyav")
            if self.decoder_backend == "pyav":
                capture = PyAVCapture(self.reader.base_path, video["frames"], fps, rgb_contract=rgb_contract)
                if (capture.width, capture.height) != (video["width"], video["height"]):
                    raise ValueError("Base decoder geometry differs from archive")
                print(f"[Siren-VLC] Base video decoder: PyAV/{capture.codec} (software)", flush=True)
            else:
                capture = self.reader.open_capture()
            if self.baseline is not None:
                reference = (PyAVCapture(self.baseline, video["frames"], fps, rgb_contract=rgb_contract) if self.decoder_backend == "pyav"
                             else cv2.VideoCapture(str(self.baseline)))
                if not reference.isOpened():
                    raise RuntimeError("Could not open the source comparison video")
            current_generation, index = -1, 0
            total = self.reader.manifest["video"]["frames"]
            while not self.stop_event.is_set():
                with self.lock:
                    generation, seek, minimum = self.generation, self.seek_index, self.minimum_index
                if generation != current_generation:
                    if not capture.set(cv2.CAP_PROP_POS_FRAMES, seek):
                        raise RuntimeError("Base decoder could not seek")
                    if reference is not None and not reference.set(cv2.CAP_PROP_POS_FRAMES, seek):
                        raise RuntimeError("Source decoder could not seek")
                    index, current_generation = seek, generation
                if index >= total:
                    self.stop_event.wait(0.02)
                    continue
                while index < minimum:
                    if not capture.grab():
                        raise RuntimeError("Base ended while catching up to the audio clock")
                    if reference is not None and not reference.grab():
                        raise RuntimeError("Source ended while catching up to the audio clock")
                    index += 1
                ok, bgr = capture.read()
                if not ok:
                    raise RuntimeError(f"Base ended before frame {index}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if not self.base_only:
                    rgb = self.reader.reconstruct(index, rgb, self.model, self.device)
                reference_rgb = None
                if reference is not None:
                    reference_ok, reference_bgr = reference.read()
                    if not reference_ok:
                        raise RuntimeError(f"Source ended before frame {index}")
                    reference_rgb = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2RGB)
                while not self.stop_event.is_set():
                    with self.lock:
                        if generation != self.generation:
                            break
                    try:
                        self.frames.put((generation, index, rgb, reference_rgb), timeout=0.02)
                        break
                    except queue.Full:
                        continue
                index += 1
        except Exception as exc:
            self.error = str(exc)
        finally:
            if capture is not None:
                capture.release()
            if reference is not None:
                reference.release()


class HybridWindow(QMainWindow):
    def __init__(self, file: Path, base_only: bool = False, baseline: Path | None = None,
                 decoder_backend: str = "pyav", device: str = "auto") -> None:
        super().__init__()
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("Device must be auto, cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if baseline is not None and not baseline.is_file():
            raise FileNotFoundError(baseline)
        self.reader = open_archive(file)
        if getattr(self.reader, "rgb_contract", LEGACY_RGB) == BT709_RGB and decoder_backend != "pyav":
            self.reader.close()
            raise ValueError("This BT.709 archive requires --decoder pyav")
        if baseline is not None:
            digest = hashlib.sha256()
            with baseline.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != self.reader.manifest["source_sha256"]:
                self.reader.close()
                raise ValueError("Comparison requires the original source recorded in this .neura file")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        self.model = None if base_only else self.reader.make_model(self.device)
        self.video = self.reader.manifest["video"]
        self.fps = self.video["fps_num"] / self.video["fps_den"]
        self.video_start_seconds = float(getattr(self.reader, "video_start", 0))
        self.current_index = -1
        self.presented_at = 0.0
        self.started_at = 0.0
        self.paused_at = 0.0
        self.playing = False
        self.generation = 0
        self.pending = None
        self.audio_clock_position = None
        self.audio_ended_at = None
        self.audio_clock_at = 0.0
        self.decoder = FrameDecoder(self.reader, self.model, self.device, baseline, base_only, decoder_backend)

        self.canvas = QLabel("Opening .neura…")
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setStyleSheet("background: black; color: white")
        self.canvas.setMinimumSize(160, 90)
        self.canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.reference_canvas = None
        if baseline is not None:
            comparison = QWidget()
            row = QHBoxLayout(comparison)
            row.setContentsMargins(0, 0, 0, 0)
            self.reference_canvas = QLabel("Opening original .mkv…")
            self.reference_canvas.setAlignment(Qt.AlignCenter)
            self.reference_canvas.setStyleSheet("background: black; color: white")
            self.reference_canvas.setMinimumSize(160, 90)
            self.reference_canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            for title, canvas in (("Original — source", self.reference_canvas),
                                  (f"Reconstructed .neura — {self.video['width']}×{self.video['height']}", self.canvas)):
                panel = QWidget()
                column = QVBoxLayout(panel)
                column.setContentsMargins(0, 0, 0, 0)
                label = QLabel(title)
                label.setAlignment(Qt.AlignCenter)
                column.addWidget(label)
                column.addWidget(canvas, 1)
                row.addWidget(panel, 1)
            self.setCentralWidget(comparison)
            self.resize(1600, 500)
        else:
            self.setCentralWidget(self.canvas)
            self.resize(self.video["width"], self.video["height"])
        self.setWindowTitle("Siren-Zip hybrid MVP — Space: pause, ←/→: seek, Esc: close")

        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(0.8)
        self.audio = QMediaPlayer(self)
        self.audio.setAudioOutput(self.audio_output)
        if self.reader.audio_path is not None:
            self.audio.setSource(QUrl.fromLocalFile(str(self.reader.audio_path.resolve())))
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        # Poll twice per frame so integer millisecond rounding and timer
        # jitter do not force skips. The media clock still selects the frame.
        self.timer.setInterval(max(1, round(500 / self.fps)))
        self.timer.timeout.connect(self._tick)
        self.decoder.start()
        QTimer.singleShot(0, self._start)

    def _present(self, index: int, rgb, reference_rgb=None) -> None:
        self.current_index = index
        self.presented_at = time.perf_counter()
        height, width = rgb.shape[:2]
        picture = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()
        self.canvas.setPixmap(QPixmap.fromImage(picture).scaled(self.canvas.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.picture = picture
        if self.reference_canvas is not None and reference_rgb is not None:
            height, width = reference_rgb.shape[:2]
            self.reference_picture = QImage(reference_rgb.data, width, height, reference_rgb.strides[0], QImage.Format_RGB888).copy()
            self.reference_canvas.setPixmap(QPixmap.fromImage(self.reference_picture).scaled(self.reference_canvas.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "picture"):
            self.canvas.setPixmap(QPixmap.fromImage(self.picture).scaled(self.canvas.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if self.reference_canvas is not None and hasattr(self, "reference_picture"):
            self.reference_canvas.setPixmap(QPixmap.fromImage(self.reference_picture).scaled(self.reference_canvas.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _start(self) -> None:
        if self.decoder.stop_event.is_set():
            return
        if self.decoder.error:
            self._tick()
            return
        try:
            generation, index, rgb, reference_rgb = self.decoder.frames.get_nowait()
        except queue.Empty:
            QTimer.singleShot(5, self._start)
            return
        if generation != self.generation:
            QTimer.singleShot(5, self._start)
            return
        if self.video_start_seconds:
            # Audio begins at zero; hold the first decoded frame until its
            # original timestamp rather than shifting the audio by this gap.
            self.pending = (generation, index, rgb, reference_rgb)
            self.canvas.setText("")
            if self.reference_canvas is not None:
                self.reference_canvas.setText("")
            self.started_at = time.perf_counter()
        else:
            self._present(index, rgb, reference_rgb)
            self.started_at = time.perf_counter() - max(0, self.current_index) / self.fps
        self.playback_clock_started_at = self.started_at
        self.audio.play()
        self.timer.start()
        self.playing = True

    def _media_seconds(self, now: float) -> float:
        if self.reader.audio_path is None:
            return now - self.started_at
        position = self.audio.position() / 1000
        if getattr(self, "video_start_seconds", 0.) and self.playing:
            if self.audio.mediaStatus() == QMediaPlayer.EndOfMedia:
                if self.audio_ended_at is None:
                    self.audio_ended_at = now
                return position + max(0., now - self.audio_ended_at)
            if position <= 0:
                return 0.
        if position <= 0:
            return now - self.started_at
        if not self.playing:
            return position
        if position != self.audio_clock_position:
            self.audio_clock_position = position
            self.audio_clock_at = now
        # Audio position reports can arrive less often than video frames.
        # Interpolate briefly, then hold if the audio clock stops updating.
        return position + min(max(0.0, now - self.audio_clock_at), .1)

    def _tick(self) -> None:
        if self.decoder.error:
            self.timer.stop()
            self.audio.pause()
            self.canvas.setText(f"Decoder failed: {self.decoder.error}")
            print(f"Hybrid decoder failed: {self.decoder.error}", file=sys.stderr, flush=True)
            return
        if self.audio.error() != QMediaPlayer.NoError:
            self.timer.stop()
            self.audio.pause()
            self.canvas.setText(f"Audio playback failed: {self.audio.errorString()}")
            return
        # Prefer the audio presentation clock once it is advancing.
        if self.playing:
            elapsed = self._media_seconds(time.perf_counter())
        else:
            elapsed = self.paused_at - self.started_at
        offset = getattr(self, "video_start_seconds", 0.)
        if elapsed < offset:
            return
        target = min(self.video["frames"] - 1, int((elapsed - offset) * self.fps + 1e-7))
        self.decoder.advance_to(target)
        latest = None
        while True:
            try:
                frame = self.pending if self.pending is not None else self.decoder.frames.get_nowait()
                self.pending = None
            except queue.Empty:
                break
            generation, index, rgb, reference_rgb = frame
            if generation != self.generation:
                continue
            if index > target and self.playing:
                self.pending = frame
                break
            latest = (index, rgb, reference_rgb)
            if not self.playing:
                break
        if latest is not None:
            self._present(*latest)
            if not self.playing:
                self.timer.stop()
        # Display the complete last-frame interval and let the source audio
        # finish naturally. Pausing at the start of the last frame cuts its
        # accompanying audio tail, even when the stored samples are exact.
        audio_done = self.reader.audio_path is None or self.audio.mediaStatus() == QMediaPlayer.EndOfMedia
        last_frame_held = time.perf_counter() - self.presented_at >= 1 / self.fps
        if self.playing and self.current_index >= self.video["frames"] - 1 and last_frame_held and audio_done:
            self.timer.stop()
            self.playing = False
            self.paused_at = time.perf_counter()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Space:
            self.audio_clock_position = None
            self.audio_ended_at = None
            if self.playing:
                self.audio.pause()
                self.timer.stop()
                self.paused_at = time.perf_counter()
            else:
                self.started_at += time.perf_counter() - self.paused_at
                self.audio.play()
                self.timer.start()
            self.playing = not self.playing
        elif event.key() in (Qt.Key_Left, Qt.Key_Right):
            self.audio_clock_position = None
            self.audio_ended_at = None
            delta = -5 if event.key() == Qt.Key_Left else 5
            target = max(0, min(self.video["frames"] - 1, max(0, self.current_index) + round(delta * self.fps)))
            timestamp = getattr(self, "video_start_seconds", 0.) + target / self.fps
            self.audio.setPosition(round(timestamp * 1000))
            self.started_at = time.perf_counter() - timestamp
            if not self.playing:
                self.paused_at = time.perf_counter()
            self.generation = self.decoder.seek(target)
            self.pending = None
            if not self.playing:
                self.timer.start()
        elif event.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.audio.stop()
        self.audio.setSource(QUrl())
        self.decoder.stop_event.set()
        self.decoder.join()
        self.reader.close()
        super().closeEvent(event)


def launch_hybrid_app(file: Path, base_only: bool = False, baseline: Path | None = None,
                      decoder_backend: str = "pyav", device: str = "auto") -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = HybridWindow(file, base_only, baseline, decoder_backend, device)
    window.show()
    window.raise_()
    window.activateWindow()
    raise SystemExit(app.exec())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--baseline", type=Path, help="Show the original source beside the reconstruction")
    parser.add_argument("--decoder", choices=("pyav", "opencv"), default="pyav", help="Software decoder backend; OpenCV retains the earlier viewer path")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Neural enhancement device; base video decoding remains software")
    args = parser.parse_args()
    launch_hybrid_app(args.file, args.base_only, args.baseline, args.decoder, args.device)


if __name__ == "__main__":
    main()
