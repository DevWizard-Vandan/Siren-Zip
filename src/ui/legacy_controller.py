"""Controller for legacy INR (.neura v1/v2), OpenCV baseline, and Siren-Cast live playback."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from src.audio.audio_player import AudioMasterClock
from src.live.broadcast_server import NeuralBroadcastServer
from src.live.stream_client import NeuralStreamClient
from src.player.neura_probe import NeuraKind, inspect_neura
from src.types.viewport import ViewportBounds


@dataclass(frozen=True)
class LegacyLoadOutcome:
    """Result returned after loading a legacy container or fallback video."""

    duration: float
    interval_ms: int
    notification: str
    tone_map_mode: Optional[str] = None


class LegacyPlaybackController:
    """Encapsulates legacy NEU2/NEUR inference, OpenCV baseline decode, and Siren-Cast streaming."""

    def __init__(self, audio_clock: AudioMasterClock) -> None:
        self.audio_clock = audio_clock
        self.stream_engine: Any = None
        self.single_engine: Any = None
        self.container_version: int = 2
        self.meta: Dict[str, Any] = {}
        self.active_file_path: Optional[str] = None

        self.baseline_cap: Optional[cv2.VideoCapture] = None
        self.baseline_fps: float = 24.0
        self.baseline_path: Optional[str] = None
        self.baseline_current_frame: int = -1
        self.baseline_cached_frame: Optional[np.ndarray] = None

        self.neural_stream_client: Optional[NeuralStreamClient] = None
        self.broadcast_server: Optional[NeuralBroadcastServer] = None
        self.is_live_stream: bool = False

    @property
    def has_active_media(self) -> bool:
        return (
            self.stream_engine is not None
            or self.single_engine is not None
            or (self.baseline_cap is not None and self.baseline_cap.isOpened())
            or (self.is_live_stream and self.neural_stream_client is not None)
        )

    def reset_engines(self, *, keep_baseline: bool = False) -> None:
        if self.neural_stream_client is not None:
            self.neural_stream_client.stop()
            self.neural_stream_client = None
        self.is_live_stream = False
        if self.stream_engine is not None:
            self.stream_engine.close()
            self.stream_engine = None
        self.single_engine = None
        if not keep_baseline and self.baseline_cap is not None:
            self.baseline_cap.release()
            self.baseline_cap = None

    def connect_live_stream(self, ws_url: str) -> None:
        import torch

        self.reset_engines(keep_baseline=False)
        self.is_live_stream = True
        self.active_file_path = ws_url
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.neural_stream_client = NeuralStreamClient(
            url=ws_url,
            device=device,
            auto_reconnect=True,
        )
        self.neural_stream_client.start()

    def load_file(self, filepath: str, *, is_split_mode: bool = False) -> LegacyLoadOutcome:
        """Load a legacy .neura (NEUR/NEU2) container or OpenCV fallback video."""
        self.active_file_path = filepath
        suffix = Path(filepath).suffix.lower()
        if suffix == ".neura":
            descriptor = inspect_neura(filepath)
            if descriptor.is_experimental_zip:
                raise ValueError("ZIP-framed experimental .neura files must open via MediaSession.")

            from src.player.engine import PlayerEngine
            from src.player.neura_reader import NeuraReader
            from src.streaming.stream_engine import StreamEngine

            if not is_split_mode and self.baseline_cap is not None:
                self.baseline_cap.release()
                self.baseline_cap = None

            self.container_version = 2 if descriptor.kind == NeuraKind.NEURAL_V2 else 1
            if self.container_version == 2:
                if self.stream_engine is not None:
                    self.stream_engine.close()
                self.stream_engine = StreamEngine(filepath, device="cuda")
                self.single_engine = None
                self.meta = self.stream_engine.header._asdict()
                duration = float(self.stream_engine.header.total_duration)
                interval_ms = max(1, round(1000.0 / self.stream_engine.header.base_fps))

                audio_bytes, codec_id, _s_rate, _ch = self.stream_engine.reader.get_audio_payload()
                codec_str = "aac" if codec_id == 1 else ("opus" if codec_id == 2 else "mp3")
                self.audio_clock.load_audio_data(audio_bytes, codec_type=codec_str)

                size_mb = descriptor.file_size / (1024.0 * 1024.0)
                w = self.stream_engine.header.native_width
                h = self.stream_engine.header.native_height
                tone_mode = "aces" if self.stream_engine.is_hdr else "linear"
                return LegacyLoadOutcome(
                    duration=duration,
                    interval_ms=interval_ms,
                    notification=f"🎬 Loaded .neura 2.0 ({w}x{h} | {size_mb:.2f} MB)",
                    tone_map_mode=tone_mode,
                )

            model, meta = NeuraReader.load(filepath, device="cuda")
            self.single_engine = PlayerEngine(model, meta, device="cuda")
            if self.stream_engine is not None:
                self.stream_engine.close()
                self.stream_engine = None
            self.meta = meta
            duration = float(meta.get("frame_count", 96) / meta.get("fps", 24.0))
            return LegacyLoadOutcome(
                duration=duration,
                interval_ms=max(1, round(1000.0 / float(meta.get("fps", 24.0)))),
                notification=f"🎬 Loaded .neura 1.0 ({meta.get('file_size_kb', 0):.1f} KB)",
            )

        if self.stream_engine is not None:
            self.stream_engine.close()
            self.stream_engine = None
        self.single_engine = None
        self.audio_clock.load_audio_file(filepath)
        duration, interval_ms = self.load_baseline_video(filepath)
        return LegacyLoadOutcome(
            duration=duration,
            interval_ms=interval_ms,
            notification=f"🎬 Loaded: {os.path.basename(filepath)}",
        )

    def load_baseline_video(self, filepath: str) -> Tuple[float, int]:
        if self.baseline_cap is not None:
            self.baseline_cap.release()
        self.baseline_cap = cv2.VideoCapture(filepath)
        duration = 12.0
        interval_ms = 16
        if self.baseline_cap.isOpened():
            self.baseline_fps = float(self.baseline_cap.get(cv2.CAP_PROP_FPS) or 24.0)
            interval_ms = max(1, round(1000.0 / self.baseline_fps))
            fc = float(self.baseline_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 100.0)
            duration = fc / self.baseline_fps
            self.baseline_path = filepath
            self.baseline_current_frame = -1
            self.baseline_cached_frame = None
            if not self.audio_clock.is_loaded:
                self.audio_clock.load_audio_file(filepath)
        return duration, interval_ms

    def get_baseline_frame_at_time(self, t_sec: float) -> Optional[np.ndarray]:
        """Decode baseline video, avoiding expensive seeks for nearby frames."""
        if self.baseline_cap is None or not self.baseline_cap.isOpened():
            return None

        target_frame = int(round(t_sec * self.baseline_fps))
        total_frames = int(self.baseline_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1_000_000)
        target_frame = max(0, min(total_frames - 1, target_frame))

        if target_frame == self.baseline_current_frame and self.baseline_cached_frame is not None:
            return self.baseline_cached_frame

        gap = target_frame - self.baseline_current_frame
        if 1 <= gap <= 8:
            skipped = True
            for _ in range(gap - 1):
                if not self.baseline_cap.grab():
                    skipped = False
                    break
            if skipped:
                ret, bgr = self.baseline_cap.read()
                if ret and bgr is not None:
                    self.baseline_current_frame = target_frame
                    self.baseline_cached_frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    return self.baseline_cached_frame

        self.baseline_cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, bgr = self.baseline_cap.read()
        if ret and bgr is not None:
            self.baseline_current_frame = target_frame
            self.baseline_cached_frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return self.baseline_cached_frame
        return None

    def render_frame(
        self,
        *,
        t_sec: float,
        width: int,
        height: int,
        viewport: ViewportBounds,
        tone_map_mode: str,
        is_playing: bool,
        last_fps: float,
        total_duration: float,
        current_zoom: float,
        on_telemetry: Optional[Callable[..., None]] = None,
    ) -> Optional[Tuple[np.ndarray, str]]:
        """Render the current frame from live stream, NEU2/NEUR, or OpenCV baseline."""
        if self.is_live_stream and self.neural_stream_client is not None:
            raw_rgb, tel = self.neural_stream_client.render_frame(
                render_width=width,
                render_height=height,
                viewport=viewport,
                tone_map_mode=tone_map_mode,
            )
            if raw_rgb is None:
                return None
            hud = (
                f"🔴 LIVE SIREN-CAST | {tel.get('fps', 0):.1f} FPS | "
                f"Eval: {tel.get('eval_time_ms', 0):.1f}ms | "
                f"Bitrate: {tel.get('bitrate_kbps', 0):.1f} kbps | GOP #{tel.get('chunk_idx', 0)}"
            )
            return raw_rgb, hud

        if self.stream_engine is not None:
            res = self.stream_engine.render_at_time(
                t_global=t_sec,
                viewport=viewport,
                render_width=width,
                render_height=height,
                tone_map_mode=tone_map_mode,
                lod_fast=is_playing,
            )
            pre_str = " (Prefetched)" if res.is_prefetched else ""
            hud = (
                f"⚡ SIREN-ZIP 2.0 [{res.chunk_idx + 1:02d}/{res.total_chunks:02d}{pre_str}] | "
                f"{last_fps:.1f} FPS | {res.eval_time_ms:.1f}ms"
            )
            if on_telemetry is not None:
                sz_mb = os.path.getsize(self.active_file_path) / (1024.0 * 1024.0) if self.active_file_path else 3.4
                on_telemetry(
                    chunk_idx=res.chunk_idx,
                    total_chunks=res.total_chunks,
                    model_size_mb=sz_mb,
                    master_time_sec=t_sec,
                    local_time_norm=res.t_local,
                    zoom_factor=current_zoom,
                    culling_saved_pct=res.culling_saved_pct,
                    paging_ms=res.paging_time_ms,
                    eval_ms=res.eval_time_ms,
                    omega_xy=float(self.meta.get("omega_xy", 30.0)),
                    omega_t=float(self.meta.get("omega_t", 10.0)),
                )
            return res.rgb_numpy, hud

        if self.single_engine is not None:
            alpha = min(1.0, max(0.0, t_sec / max(0.001, total_duration)))
            res_single = self.single_engine.render_viewport(
                t_val=-1.0 + 2.0 * alpha,
                viewport=viewport,
                render_width=width,
                render_height=height,
                lod_fast=is_playing,
            )
            return res_single.rgb_numpy, f"⚡ SIREN-ZIP 1.0 | {last_fps:.1f} FPS | {res_single.compute_time_ms:.1f}ms"

        if self.baseline_cap is not None and self.baseline_cap.isOpened():
            frame = self.get_baseline_frame_at_time(t_sec)
            if frame is None:
                return None
            if frame.shape[1] > width or frame.shape[0] > height:
                scale = min(width / frame.shape[1], height / frame.shape[0])
                display_size = (
                    max(1, round(frame.shape[1] * scale)),
                    max(1, round(frame.shape[0] * scale)),
                )
                raw_rgb = cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA)
            else:
                raw_rgb = frame
            return raw_rgb, f"🎬 Baseline Video | {last_fps:.1f} FPS"

        return None

    def render_4k_snapshot(
        self,
        *,
        t_sec: float,
        total_duration: float,
        viewport: ViewportBounds,
        tone_map_mode: str,
        shot_w: int = 3840,
        shot_h: int = 2160,
    ) -> np.ndarray:
        if self.stream_engine is not None:
            return self.stream_engine.render_at_time(
                t_global=t_sec,
                viewport=viewport,
                render_width=shot_w,
                render_height=shot_h,
                tone_map_mode=tone_map_mode,
            ).rgb_numpy
        if self.single_engine is not None:
            alpha = min(1.0, max(0.0, t_sec / max(0.001, total_duration)))
            return self.single_engine.render_viewport(
                t_val=-1.0 + 2.0 * alpha,
                viewport=viewport,
                render_width=shot_w,
                render_height=shot_h,
            ).rgb_numpy
        frame = self.get_baseline_frame_at_time(t_sec)
        return cv2.resize(frame, (shot_w, shot_h)) if frame is not None else np.zeros((shot_h, shot_w, 3), dtype=np.uint8)
