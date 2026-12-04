"""Frame producers for SIREN-VLC local playback and comparison."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from queue import Empty, Full, Queue
import tempfile
from threading import Event, Lock
import time

import av
from av.video.reformatter import VideoReformatter
import cv2
from PySide6.QtCore import QThread, Signal

from src.hybrid.archive_export import Cancelled, hash_file
from src.hybrid.media_capture import BT709_RGB, LEGACY_RGB, PyAVCapture, validate_bt709_frame
from src.hybrid.package import HybridReader, open_archive
from src.player.neura_probe import inspect_neura


@dataclass(frozen=True)
class MediaInfo:
    path: str
    bytes: int
    width: int
    height: int
    fps: float | None
    duration: float | None
    video_codec: str
    audio_codec: str
    video_bitrate: int | None
    audio_bitrate: int | None
    decoder: str
    container: str
    sha256: str | None = None
    source_sha256: str | None = None
    fps_ratio: str | None = None


@dataclass
class Frame:
    generation: int
    index: int
    pts: float
    rgb: object
    decode_ms: float
    prepare_ms: float


def _display_size(width, height, limit):
    scale = min(1, limit / width, (limit * 9 / 16) / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _rgb(reformatter, frame, width, height, contract=None):
    options = {"format": "rgb24", "width": width, "height": height, "threads": 1}
    if contract == BT709_RGB:
        validate_bt709_frame(frame)
        options.update(src_colorspace="ITU709", src_color_range="MPEG", dst_color_range="JPEG")
    elif contract == LEGACY_RGB:
        options["src_colorspace"] = "ITU601"
    return reformatter.reformat(frame, **options).to_ndarray()


class StandardTrack:
    def __init__(self, path, limit, check, verify):
        self.container = av.open(str(path))
        try:
            self.video = next(iter(self.container.streams.video), None)
            if self.video is None:
                raise ValueError("The file has no video stream.")
            video = self.video
            audio = next(iter(self.container.streams.audio), None)
            self.origin = Fraction(self.container.start_time or 0, av.time_base)
            self.start = max(0., float((video.start_time or 0) * video.time_base - self.origin))
            rate = video.average_rate or video.base_rate
            duration = self.container.duration
            if duration is None and video.duration is not None:
                duration = float(video.duration * video.time_base) * av.time_base
            video.codec_context.thread_count = 4
            self.info = MediaInfo(str(path), path.stat().st_size, video.width, video.height,
                                  float(rate) if rate else None, float(duration / av.time_base) if duration else None,
                                  video.codec_context.codec.canonical_name, audio.codec_context.codec.canonical_name if audio else "None",
                                  video.codec_context.bit_rate or None,
                                  (audio.codec_context.bit_rate or None) if audio else None,
                                  f"PyAV / {video.codec_context.name}", self.container.format.name,
                                  sha256=hash_file(path, check) if verify else None,
                                  fps_ratio=str(rate) if rate else None)
            self.audio = path if audio else None
            self.size = _display_size(video.width, video.height, limit)
            self.iterator = iter(self.container.decode(video))
            self.reformatter = VideoReformatter()
            self.target = 0.
            self.pending = None
        except BaseException:
            self.close()
            raise

    def seek(self, seconds):
        timestamp = int((self.origin + Fraction(str(seconds))) / self.video.time_base)
        self.container.seek(timestamp, stream=self.video, backward=True)
        self.iterator = iter(self.container.decode(self.video))
        self.target = seconds
        self.pending = None

    def read(self, check):
        if self.pending is not None:
            value, self.pending = self.pending, None
            return value
        previous = None
        for frame in self.iterator:
            check()
            if frame.pts is None:
                raise ValueError("The video decoder did not return presentation timestamps.")
            pts = float(frame.pts * frame.time_base - self.origin)
            if pts + .002 < self.target:
                previous = frame, pts
                continue
            if pts > self.target + .002 and previous is not None:
                self.pending = frame, pts
                return previous
            return frame, pts
        return previous

    def prepare(self, frame):
        rgb = _rgb(self.reformatter, frame, *self.size)
        if frame.rotation:
            turns = round(frame.rotation / 90) % 4
            if turns:
                import numpy as np
                rgb = np.ascontiguousarray(np.rot90(rgb, turns))
        return rgb

    def close(self):
        self.container.close()


class ArchiveTrack:
    def __init__(self, path, limit, check, options):
        self.reader = open_archive(path, check)
        self.capture = None
        try:
            import torch
            base_only, backend, device = options
            contract = getattr(self.reader, "rgb_contract", LEGACY_RGB)
            if contract == BT709_RGB and backend != "pyav":
                raise ValueError("This archive's BT.709 profile requires the PyAV decoder.")
            self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
            if self.device.type == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable.")
            self.model = None if base_only else self.reader.make_model(self.device)
            self.base_only = base_only
            self.contract = contract
            self.backend = backend
            manifest = self.reader.manifest
            video = manifest["video"]
            self.rate = Fraction(video["fps_num"], video["fps_den"])
            self.frames = video["frames"]
            self.start = float(getattr(self.reader, "video_start", 0))
            self.index = 0
            self.size = _display_size(video["width"], video["height"], limit)
            self.reformatter = VideoReformatter()
            self.capture = (PyAVCapture(self.reader.base_path, self.frames, self.rate, rgb_contract=contract)
                            if backend == "pyav" else self.reader.open_capture())
            if (int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (video["width"], video["height"]):
                raise ValueError("Archive base dimensions do not match the manifest.")
            self.audio = self.reader.audio_path
            with av.open(str(self.reader.base_path)) as base:
                video_stream = base.streams.video[0]
                codec = video_stream.codec_context.codec.canonical_name
                video_bitrate = video_stream.codec_context.bit_rate or None
            audio_codec, audio_bitrate = "None", None
            duration = self.start + self.frames / float(self.rate)
            if self.audio:
                with av.open(str(self.audio)) as media:
                    audio_stream = media.streams.audio[0]
                    audio_codec = audio_stream.codec_context.codec.canonical_name
                    audio_bitrate = audio_stream.codec_context.bit_rate or None
                    if media.duration:
                        duration = max(duration, media.duration / av.time_base)
            decoder = f"PyAV / {self.capture.codec}" if backend == "pyav" else "OpenCV / FFmpeg"
            if not base_only and isinstance(self.reader, HybridReader):
                decoder += f" + neural ({self.device.type})"
            elif not base_only and (len(self.reader.records) if hasattr(self.reader, "records") else 0):
                decoder += " + sparse correction"
            elif not base_only and getattr(self.reader, "filter_coefficients", None) is not None:
                decoder += " + fitted filter"
            self.info = MediaInfo(str(path), path.stat().st_size, video["width"], video["height"], float(self.rate), duration,
                                  codec, audio_codec, video_bitrate, audio_bitrate, decoder,
                                  f"{manifest['profile']} v{manifest['version']}", source_sha256=manifest["source_sha256"],
                                  fps_ratio=str(self.rate))
        except BaseException:
            self.close()
            raise

    def seek(self, seconds):
        self.index = max(0, min(self.frames - 1, int((seconds - self.start + .002) * self.rate)))
        if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.index):
            raise ValueError("Archive decoder could not seek.")

    def read(self, check):
        if self.index >= self.frames:
            return None
        if self.backend == "pyav":
            frame = self.capture.read_frame()
            if frame is None:
                raise ValueError("Archive video ended before its declared frame count.")
            pts = self.start + float(frame.pts * frame.time_base - self.capture.start)
        else:
            ok, frame = self.capture.read()
            if not ok:
                raise ValueError("Archive video ended before its declared frame count.")
            pts = self.start + self.index / float(self.rate)
        index = self.index
        self.index += 1
        return (index, frame), pts

    def prepare(self, value):
        index, frame = value
        enhanced = not self.base_only and self.reader.enhance_at(index)
        if self.backend == "pyav":
            size = (frame.width, frame.height) if enhanced else self.size
            rgb = _rgb(self.reformatter, frame, *size, self.contract)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if enhanced:
            rgb = self.reader.reconstruct(index, rgb, self.model, self.device)
        if rgb.shape[1::-1] != self.size:
            rgb = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA)
        return rgb

    def close(self):
        if self.capture is not None:
            self.capture.release()
        self.reader.close()


class LegacyTrack:
    def __init__(self, path, limit, check):
        from src.player.neura_reader import NeuraReader
        from src.player.engine import PlayerEngine
        from src.streaming.stream_engine import StreamEngine

        self.temporary = None
        self.audio = None
        self.index = 0
        meta = NeuraReader.inspect_header(str(path))
        self.rate = float(meta["fps"])
        self.size = _display_size(meta["width"], meta["height"], limit)
        self.version = meta["version"]
        duration = meta["total_duration"] if self.version == 2 else meta["frame_count"] / self.rate
        self.frames = max(1, round(duration * self.rate))
        codec = "None"
        self.engine = None
        try:
            if self.version == 2:
                self.engine = StreamEngine(str(path))
                reader = self.engine.reader
                header = reader.header
                if header.audio_payload_size:
                    codec = {1: "aac", 2: "opus", 3: "mp3", 4: "pcm"}.get(header.audio_codec_type, "unknown")
                    if codec in ("aac", "opus", "mp3"):
                        self.temporary = tempfile.TemporaryDirectory(prefix="siren-legacy-")
                        self.audio = Path(self.temporary.name) / f"audio.{codec}"
                        start = header.audio_payload_offset
                        stop = start + header.audio_payload_size
                        with self.audio.open("wb") as output:
                            for offset in range(start, stop, 1024 * 1024):
                                check()
                                output.write(reader.mm[offset:min(offset + 1024 * 1024, stop)])
                device = self.engine.device
            else:
                model, _ = NeuraReader.load(str(path))
                device = next(model.parameters()).device
                self.engine = PlayerEngine(model, meta, device=device)
            self.info = MediaInfo(str(path), path.stat().st_size, meta["width"], meta["height"], self.rate, duration,
                                  type(self.engine.model).__name__, codec, None, None,
                                  f"Siren neural evaluator ({device.type})", f"NEUR v{self.version}")
        except BaseException:
            self.close()
            raise

    def seek(self, seconds):
        self.index = max(0, min(self.frames - 1, int(seconds * self.rate)))

    def read(self, check):
        if self.index >= self.frames:
            return None
        index = self.index
        self.index += 1
        pts = index / self.rate
        if self.version == 2:
            result = self.engine.render_at_time(pts, render_width=self.size[0], render_height=self.size[1])
        else:
            result = self.engine.render_viewport(t_val=-1 + 2 * index / max(1, self.frames - 1),
                                                 render_width=self.size[0], render_height=self.size[1])
        return result.rgb_numpy, pts

    def prepare(self, frame):
        return frame

    def close(self):
        if self.version == 2 and self.engine is not None:
            self.engine.close()
        if self.temporary is not None:
            self.temporary.cleanup()


class TrackWorker(QThread):
    ready = Signal(int, object, object)
    failed = Signal(int, str)

    def __init__(self, slot, path, comparison, options, parent):
        super().__init__(parent)
        self.slot, self.path, self.options = slot, Path(path), options
        self.comparison = comparison
        self.frames = Queue(maxsize=3)
        self.cancelled = Event()
        self.changed = Event()
        self.lock = Lock()
        self.request = (0, 0.)
        self.ended = -1
        self.discard_before = 0.

    def seek(self, generation, seconds):
        with self.lock:
            self.request = generation, seconds
            self.discard_before = 0.
            while True:
                try:
                    self.frames.get_nowait()
                except Empty:
                    break
        self.changed.set()

    def stop(self):
        self.cancelled.set()
        self.changed.set()

    def check(self):
        if self.cancelled.is_set():
            raise Cancelled()

    def run(self):
        track = None
        try:
            limit = 960 if self.comparison else 1920
            if self.path.suffix.lower() != ".neura":
                track = StandardTrack(self.path, limit, self.check, self.comparison)
            elif inspect_neura(self.path).is_experimental_zip:
                track = ArchiveTrack(self.path, limit, self.check, self.options)
            else:
                track = LegacyTrack(self.path, limit, self.check)
            self.check()
            self.ready.emit(self.slot, track.info, track.audio)
            generation, index = -1, 0
            while not self.cancelled.is_set():
                with self.lock:
                    requested, seconds = self.request
                if requested != generation:
                    if requested or seconds:
                        track.seek(seconds)
                    generation, index = requested, 0
                if self.ended == generation:
                    self.changed.wait(.025)
                    self.changed.clear()
                    continue
                started = time.perf_counter()
                result = track.read(self.check)
                decoded = time.perf_counter()
                if result is None:
                    self.ended = generation
                    continue
                raw, pts = result
                if pts < self.discard_before:
                    index += 1
                    continue
                rgb = track.prepare(raw)
                frame = Frame(generation, index, pts, rgb, (decoded - started) * 1000,
                              (time.perf_counter() - decoded) * 1000)
                while not self.cancelled.is_set():
                    with self.lock:
                        if generation != self.request[0]:
                            break
                        try:
                            self.frames.put_nowait(frame)
                            break
                        except Full:
                            pass
                    self.changed.wait(.005)
                    self.changed.clear()
                index += 1
        except Cancelled:
            pass
        except Exception as error:
            if not self.cancelled.is_set():
                self.failed.emit(self.slot, str(error))
                # Keep extracted media available until the GUI stops audio.
                self.cancelled.wait()
        finally:
            if track is not None:
                track.close()
