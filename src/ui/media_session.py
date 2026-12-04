"""A shared local playback timeline for one video or an original/archive pair."""

from queue import Empty
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QSizePolicy, QSlider, QSplitter,
                               QVBoxLayout, QWidget)

from src.player.media_tracks import TrackWorker
from src.ui.comparison_dashboard import ComparisonDashboard


class VideoSurface(QWidget):
    painted = Signal(object, float, bool)
    fullscreen_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(120, 80)
        self.frame = None
        self.rgb = None
        self.image = None
        self.playing = False
        self.reported = None
        self.fullscreen = False

    def submit(self, frame, rgb, playing):
        rgb = np.ascontiguousarray(rgb)
        self.frame, self.rgb, self.playing = frame, rgb, playing
        h, w = rgb.shape[:2]
        self.image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
        self.update()

    def paintEvent(self, event):
        started = time.perf_counter()
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#000000" if self.fullscreen else "#080b0f"))
        if self.image is not None:
            fitted = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            rect = QRectF((self.width() - fitted.width()) / 2, (self.height() - fitted.height()) / 2,
                          fitted.width(), fitted.height())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(rect, self.image)
        painter.end()
        if self.frame is not None and self.reported is not self.frame:
            self.reported = self.frame
            self.painted.emit(self.frame, (time.perf_counter() - started) * 1000, self.playing)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.fullscreen_requested.emit()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)


class MediaSession(QWidget):
    position_changed = Signal(float, float)
    playing_changed = Signal(bool)
    status_changed = Signal(str)
    finished = Signal()
    failed = Signal(str)
    fullscreen_requested = Signal()

    def __init__(self, paths, options, worker_owner, process_frame, parent=None):
        super().__init__(parent)
        self.process_frame = process_frame
        self.comparison = len(paths) == 2
        self.infos = [None] * len(paths)
        self.audio_paths = [None] * len(paths)
        self.pending = [None] * len(paths)
        self.candidates = [None] * len(paths)
        self.submitted = [None] * len(paths)
        self.painted = [None] * len(paths)
        self.workers = []
        self.surfaces = []
        self.panels = []
        self.pane_headers = []
        self.fullscreen_headers = None
        self.fullscreen = False
        self.view_mode = "split"
        self.outputs = []
        self.players = []
        self.audio_controls = []
        self.ready = self.playing = self.wants_play = self.disposed = False
        self.preview = True
        self.generation = 0
        self.position = self.duration = self.anchor_position = self.active_total = 0.
        self.speed = self.volume = 1.
        self.muted = self.night = False
        self.anchor_clock = self.last_audio_check = self.last_drift = 0.
        self._audio_clock_slot = None
        self._audio_clock_ms = None
        self._audio_clock_at = 0.
        self._audio_started_at = 0.
        self._audio_ended_at = None
        self._audio_ended_pos = 0.
        self._last_audio_seek = [0.0] * len(paths)
        self.tolerance = .025
        self.pair_frames = False
        self.last_error = None
        self.status_label = QLabel("Opening and verifying media…")
        self.status_label.setContentsMargins(12, 4, 12, 4)
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("SessionStatus")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 3, 12, 8)
        layout.setSpacing(3)
        layout.addWidget(self.status_label)
        self.videos = videos = QSplitter(Qt.Orientation.Horizontal)
        videos.setChildrenCollapsible(False)
        vertical = QSplitter(Qt.Orientation.Vertical)
        vertical.addWidget(videos)
        layout.addWidget(vertical, 1)
        self.dashboard = ComparisonDashboard(self) if self.comparison else None
        if self.dashboard:
            self.fullscreen_headers = QFrame(self)
            self.fullscreen_headers.setObjectName("FullscreenTrackControls")
            self.fullscreen_header_row = QHBoxLayout(self.fullscreen_headers)
            self.fullscreen_header_row.setContentsMargins(8, 2, 8, 0)
            self.fullscreen_headers.hide()
            vertical.addWidget(self.dashboard)
            vertical.setStretchFactor(0, 4)
            vertical.setStretchFactor(1, 1)
            vertical.setSizes([420, 210])
            self.dashboard.show_drift(None)
        for slot, path in enumerate(paths):
            surface = VideoSurface()
            surface.painted.connect(lambda frame, ms, playing, i=slot: self._on_paint(i, frame, ms, playing))
            surface.fullscreen_requested.connect(self.fullscreen_requested)
            panel = QFrame()
            panel.setObjectName("VideoPane")
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(4, 4, 4, 4)
            panel_layout.setSpacing(0)
            if self.comparison:
                pane_header = QFrame()
                pane_header.setObjectName("PaneHeader")
                header = QHBoxLayout(pane_header)
                header.setContentsMargins(9, 3, 9, 7)
                title = QVBoxLayout()
                title.setSpacing(0)
                label = QLabel("Original" if slot == 0 else ".neura")
                label.setObjectName("PaneTitle")
                label.setStyleSheet(f"color: {'#7bd2ff' if slot == 0 else '#b9f07c'};")
                label.setToolTip(str(path))
                title.addWidget(label)
                name = QLabel(Path(path).name)
                name.setObjectName("PaneFile")
                name.setToolTip(str(path))
                name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
                title.addWidget(name)
                header.addLayout(title, 1)
            enabled = QCheckBox("Audio")
            enabled.setChecked(slot == 0)
            enabled.setEnabled(False)
            volume = QSlider(Qt.Orientation.Horizontal)
            volume.setRange(0, 100)
            volume.setValue(100)
            volume.setFixedWidth(76)
            volume.setEnabled(False)
            volume.setToolTip("Track volume")
            if self.comparison:
                header.addWidget(enabled)
                header.addWidget(volume)
                panel_layout.addWidget(pane_header)
                self.pane_headers.append(pane_header)
            else:
                enabled.setParent(panel)
                volume.setParent(panel)
                enabled.hide()
                volume.hide()
            panel_layout.addWidget(surface, 1)
            videos.addWidget(panel)
            videos.setStretchFactor(slot, 1)
            self.surfaces.append(surface)
            self.panels.append(panel)
            self.audio_controls.append((enabled, volume))
            enabled.toggled.connect(lambda checked, i=slot: self._change_audio(i))
            volume.valueChanged.connect(lambda value, i=slot: self._change_audio(i))
            output = QAudioOutput(self)
            player = QMediaPlayer(self)
            player.setAudioOutput(output)
            player.tracksChanged.connect(lambda p=player: self._disable_qt_video(p))
            player.mediaStatusChanged.connect(lambda status, i=slot: self._on_audio_status(i, status))
            player.errorOccurred.connect(lambda error, message, i=slot: self._audio_error(i, message))
            self.outputs.append(output)
            self.players.append(player)
            self._change_audio(slot)
            worker = TrackWorker(slot, path, self.comparison, options, worker_owner)
            worker.ready.connect(self._track_ready)
            worker.failed.connect(self._track_failed)
            worker.finished.connect(worker.deleteLater)
            self.workers.append(worker)
        self.timer = QTimer(self, interval=5, timerType=Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        for worker in self.workers:
            worker.start()

    @property
    def fps(self):
        return next((info.fps for info in reversed(self.infos) if info and info.fps), None)

    def set_fullscreen(self, header_layout):
        enabled = header_layout is not None
        if enabled == self.fullscreen:
            return
        self.fullscreen = enabled
        self.layout().setContentsMargins(*((0, 0, 0, 0) if enabled else (12, 3, 12, 8)))
        self.videos.setHandleWidth(0 if enabled else -1)
        self.status_label.setVisible(not self.ready or bool(self.last_error) or (self.comparison and not enabled))
        if self.fullscreen_headers is not None:
            if enabled:
                header_layout.addWidget(self.fullscreen_headers)
                for header in self.pane_headers:
                    self.fullscreen_header_row.addWidget(header, 1)
                self.fullscreen_headers.show()
            else:
                for panel, header in zip(self.panels, self.pane_headers):
                    panel.layout().insertWidget(0, header)
                self.fullscreen_headers.hide()
                self.fullscreen_headers.setParent(self)
            self._update_pane_headers()
        for panel, surface in zip(self.panels, self.surfaces):
            margin = 0 if enabled else 4
            panel.layout().setContentsMargins(margin, margin, margin, margin)
            panel.setStyleSheet("QFrame#VideoPane { background: black; border: none; }" if enabled else "")
            surface.fullscreen = enabled
            surface.update()

    def _update_pane_headers(self):
        for slot, header in enumerate(self.pane_headers):
            header.setVisible(self.view_mode in ("split", ("original", "archive")[slot]))

    def set_view_mode(self, mode):
        if not self.comparison or mode == self.view_mode:
            return
        if mode not in ("split", "original", "archive"):
            raise ValueError("Unknown comparison view")
        if self.playing:
            self.dashboard.sample(self.position, self._active(time.perf_counter()), force=True)
        self.view_mode = mode
        self.dashboard.view_mode = mode
        for slot, panel in enumerate(self.panels):
            panel.setVisible(mode == "split" or mode == ("original", "archive")[slot])
            frame = self.submitted[slot]
            if frame is not None:
                self.dashboard.stats[slot].skip(frame)
                self.surfaces[slot].reported = frame
        if mode == "split":
            self.videos.setSizes([1, 1])
        self._update_pane_headers()
        self._update_drift()

    def _track_ready(self, slot, info, audio):
        if self.disposed or self.last_error:
            return
        self.infos[slot] = info
        self.audio_paths[slot] = audio
        if any(item is None for item in self.infos):
            return
        if self.comparison:
            original, archive = self.infos
            if archive.source_sha256 and archive.source_sha256 != original.sha256:
                self._track_failed(0, "Choose the exact original file recorded in this .neura archive.")
                return
            self.dashboard.set_media(self.infos)
            if original.fps and archive.fps:
                same_rate = abs(original.fps - archive.fps) / archive.fps < .001
                self.pair_frames = same_rate and bool(archive.source_sha256)
                self.tolerance = .006 if same_rate and archive.source_sha256 else .55 / min(original.fps, archive.fps) + .003
            self.status_label.setText("Original source verified" if archive.source_sha256
                                      else "Legacy archive has no source hash. Alignment uses frame time.")
        else:
            self.status_label.hide()
        durations = [item.duration for item in self.infos if item.duration]
        self.duration = min(durations) if durations else 0.
        for i, audio_path in enumerate(self.audio_paths):
            if audio_path is not None:
                self.players[i].setSource(QUrl.fromLocalFile(str(audio_path)))
                for control in self.audio_controls[i]:
                    control.setEnabled(True)
        if self.comparison and self.audio_paths[0] is None and self.audio_paths[1] is not None:
            self.audio_controls[1][0].setChecked(True)
        self.ready = True
        if self.fullscreen:
            self.status_label.hide()
        self.status_changed.emit("Local media ready")
        self.position_changed.emit(self.position, self.duration)
        self.timer.start()

    def _track_failed(self, slot, message):
        if self.last_error or self.disposed:
            return
        self.last_error = message
        self._pause()
        self.timer.stop()
        self.status_label.setText(message)
        self.status_label.show()
        self.failed.emit(message)
        self._stop_tracks()

    def _audio_error(self, slot, message):
        if not self.disposed and self.audio_paths[slot]:
            detail = f"{'Original' if slot == 0 else '.neura'} audio: {message}"
            self.status_label.setText(detail)
            if self.fullscreen:
                self.status_changed.emit(detail)
            else:
                self.status_label.show()

    @staticmethod
    def _disable_qt_video(player):
        if player.activeVideoTrack() != -1:
            player.setActiveVideoTrack(-1)

    def _on_audio_status(self, slot, status):
        if self.disposed or self.audio_paths[slot] is None:
            return
        if status == QMediaPlayer.MediaStatus.LoadedMedia and self.position > 0:
            player = self.players[slot]
            target = round(self.position * 1000)
            if player.isSeekable() and abs(player.position() - target) > 80:
                player.setPosition(target)
                self._last_audio_seek[slot] = time.perf_counter()

    def _primary_audio_slot(self):
        fallback = None
        for i, audio_path in enumerate(self.audio_paths):
            if audio_path is None or self.players[i].error() != QMediaPlayer.Error.NoError:
                continue
            if self.audio_controls[i][0].isChecked():
                return i
            if fallback is None:
                fallback = i
        return fallback

    def _change_audio(self, slot):
        enabled, volume = self.audio_controls[slot]
        output = self.outputs[slot]
        level = min(1., self.volume * volume.value() / 100)
        output.setVolume(.5 + .5 * level if self.night and level else level)
        output.setMuted(self.muted or not enabled.isChecked())
        if hasattr(self, "players") and slot < len(self.players) and self.playing and enabled.isChecked():
            self._audio_clock_slot = self._primary_audio_slot()
            self._audio_clock_ms = None
            self._audio_clock_at = time.perf_counter()
            self._align_audio(slot, self.position, force=True)

    def set_volume(self, volume, *, muted=None, night=None):
        self.volume = volume
        if muted is not None:
            self.muted = muted
        if night is not None:
            self.night = night
        for slot in range(len(self.outputs)):
            self._change_audio(slot)

    def set_speed(self, speed):
        if self.playing:
            now = time.perf_counter()
            self.active_total += now - self.anchor_clock
            self.anchor_position = self._time(now)
            self.anchor_clock = now
            self._audio_started_at = now
        self.speed = speed
        for player in self.players:
            player.setPlaybackRate(speed)

    def _time(self, now):
        slot = self._primary_audio_slot()
        if slot is None:
            return self.anchor_position + (now - self.anchor_clock) * self.speed
        player = self.players[slot]
        if player.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia:
            if self._audio_ended_at is None:
                self._audio_ended_at = now
                self._audio_ended_pos = max(self.anchor_position, player.position() / 1000.0)
            return self._audio_ended_pos + max(0.0, now - self._audio_ended_at) * self.speed
        pos_ms = player.position()
        if self._audio_clock_slot != slot:
            self._audio_clock_slot = slot
            self._audio_clock_ms = None
            self._audio_clock_at = now
        if self._audio_clock_ms is None:
            start_ms = round(self.anchor_position * 1000)
            if abs(pos_ms - start_ms) > 10 and pos_ms >= max(0, start_ms - 50):
                self._audio_clock_ms = pos_ms
                self._audio_clock_at = now
            elif now - self._audio_started_at < 1.2:
                return self.anchor_position
            else:
                return self.anchor_position + (now - self._audio_started_at - 1.2) * self.speed
        if pos_ms != self._audio_clock_ms:
            self._audio_clock_ms = pos_ms
            self._audio_clock_at = now
        return (self._audio_clock_ms / 1000.0) + min(max(0.0, now - self._audio_clock_at), 0.15) * self.speed

    def _active(self, now):
        return self.active_total + (now - self.anchor_clock if self.playing else 0.)

    def _align_audio(self, slot, position, force=False):
        player = self.players[slot]
        if self.audio_paths[slot] is None or player.error() != QMediaPlayer.Error.NoError:
            return
        if player.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia and not force:
            return
        target = round(position * 1000)
        if target >= player.duration() > 0:
            return
        now = time.perf_counter()
        if force:
            if player.isSeekable() and abs(player.position() - target) > 40:
                player.setPosition(target)
                self._last_audio_seek[slot] = now
        else:
            # Never seek the primary audio clock mid-playback; only align a secondary unmuted track if drift is large.
            primary = self._primary_audio_slot()
            if slot != primary and self.audio_controls[slot][0].isChecked():
                if player.isSeekable() and abs(player.position() - target) > 250 and now - self._last_audio_seek[slot] >= 1.5:
                    player.setPosition(target)
                    self._last_audio_seek[slot] = now
        if player.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
            player.play()

    def _start(self):
        self.playing = True
        now = time.perf_counter()
        self.anchor_position = self.position
        self.last_audio_check = self.anchor_clock = self._audio_started_at = now
        self._audio_clock_slot = self._primary_audio_slot()
        self._audio_clock_ms = None
        self._audio_clock_at = now
        self._audio_ended_at = None
        self._audio_ended_pos = self.position
        for slot in range(len(self.players)):
            self._align_audio(slot, self.position, force=True)
        self.playing_changed.emit(True)
        self.timer.start()

    def _pause(self):
        was_playing = self.playing
        if was_playing:
            now = time.perf_counter()
            self.active_total = self._active(now)
            self.position = self._time(now)
            if self.duration:
                self.position = min(self.duration, self.position)
        self.playing = self.wants_play = False
        for player in self.players:
            player.pause()
        if was_playing and self.dashboard:
            self.dashboard.sample(self.position, self.active_total, force=True)
        if was_playing:
            self.playing_changed.emit(False)

    def toggle(self):
        if self.last_error or self.disposed:
            return
        if self.playing or self.wants_play:
            self._pause()
            return
        self.wants_play = True
        if self.ready and not self.preview:
            if self.duration and self.position >= self.duration - .001:
                self.seek(0., resume=True)
            else:
                self._start()

    def seek(self, seconds, resume=None):
        if not self.ready or self.last_error:
            return
        if resume is None:
            resume = self.playing or self.wants_play
        self._pause()
        self.wants_play = resume
        self.position = max(0., min(self.duration or seconds, seconds))
        self.generation += 1
        self.preview = True
        for i, worker in enumerate(self.workers):
            self.pending[i] = self.candidates[i] = self.submitted[i] = self.painted[i] = None
            worker.seek(self.generation, self.position)
            if self.players[i].isSeekable():
                self.players[i].setPosition(round(self.position * 1000))
        if self.dashboard:
            self.dashboard.show_drift(None)
        self.position_changed.emit(self.position, self.duration)
        self.timer.start()

    def _take(self, slot):
        if self.pending[slot] is None:
            try:
                frame = self.workers[slot].frames.get_nowait()
            except Empty:
                return None
            if frame.generation != self.generation:
                return None
            self.workers[slot].changed.set()
            self.pending[slot] = frame
        return self.pending[slot]

    def _paint_candidates(self, preview=False):
        frames = [new or old for new, old in zip(self.candidates, self.submitted)]
        if any(frame is None for frame in frames):
            return False
        if self.comparison and abs(frames[1].pts - frames[0].pts) > self.tolerance:
            if preview:
                first = 0 if frames[0].pts < frames[1].pts else 1
                self.candidates[first] = None
                if self.workers[first].ended == self.generation and self.workers[first].frames.empty():
                    self._track_failed(first, "The two videos have no aligned frames at this position.")
            return False
        for slot, frame in enumerate(frames):
            if self.submitted[slot] is not frame:
                rgb = self.process_frame(frame.rgb, frame.pts) if not self.comparison else frame.rgb
                self.surfaces[slot].submit(frame, rgb, not preview)
                if self.dashboard and self.panels[slot].isHidden():
                    self.dashboard.stats[slot].skip(frame)
                self.submitted[slot] = frame
            self.candidates[slot] = None
        return True

    def _collect_due_frames(self):
        if self.pair_frames:
            for _ in range(8):
                left, right = (self._take(i) for i in range(2))
                if left is None or right is None:
                    break
                if abs(left.pts - right.pts) > self.tolerance:
                    self.pending[0 if left.pts < right.pts else 1] = None
                    continue
                if max(left.pts, right.pts) > self.position + .002:
                    break
                self.candidates[:] = left, right
                self.pending[:] = None, None
            return
        for i in range(len(self.workers)):
            for _ in range(4):
                frame = self._take(i)
                if frame is None or frame.pts > self.position + .002:
                    break
                self.candidates[i] = frame
                self.pending[i] = None

    def _on_paint(self, slot, frame, ms, playing):
        if frame.generation != self.generation:
            return
        self.painted[slot] = frame
        if self.dashboard:
            self.dashboard.stats[slot].record(frame, ms, playing)
            if not playing:
                self._update_drift()

    def _update_drift(self):
        left, right = self.painted
        both = left and right and self.view_mode == "split"
        self.dashboard.show_drift((right.pts - left.pts) * 1000 if both else None,
                                  (self.position - min(left.pts, right.pts)) * 1000 if both else None)

    def _tick(self):
        if self.preview:
            for i in range(len(self.workers)):
                if self.candidates[i] is None:
                    self.candidates[i] = self._take(i)
                    self.pending[i] = None
                    if self.candidates[i] is None and self.workers[i].ended == self.generation:
                        self._track_failed(i, "There is no decodable video at this position.")
                        return
            if self._paint_candidates(preview=True):
                self.preview = False
                if self.wants_play:
                    self._start()
                else:
                    self.timer.stop()
            return
        if not self.playing:
            return
        now = time.perf_counter()
        target = self._time(now)
        self.position = min(target, self.duration) if self.duration else target
        generation = self.generation
        for worker in self.workers:
            # Once well behind, avoid RGB conversion/reconstruction for stale
            # decoded frames. The sequence numbers still account for the drops.
            worker.discard_before = max(0., self.position - .25)
        self._collect_due_frames()
        self._paint_candidates()
        self.position_changed.emit(self.position, self.duration)
        if generation != self.generation or not self.playing:
            return
        if now - self.last_audio_check >= .35:
            self.last_audio_check = now
            for slot in range(len(self.players)):
                self._align_audio(slot, self.position)
            if self.dashboard:
                self._update_drift()
        if self.dashboard:
            self.dashboard.sample(self.position, self._active(now))
        drained = all(worker.ended == self.generation and worker.frames.empty() for worker in self.workers) and not any(self.pending)
        if (self.duration and target >= self.duration and (drained or target >= self.duration + .5)) or (not self.duration and drained):
            self._pause()
            self.timer.stop()
            self.finished.emit()

    def _stop_tracks(self):
        for player in self.players:
            player.stop()
            player.setSource(QUrl())
        for worker in self.workers:
            worker.stop()

    def dispose(self):
        if not self.disposed:
            self.disposed = True
            self.set_fullscreen(None)
            self.timer.stop()
            self._stop_tracks()
            if self.dashboard:
                self.dashboard.dispose()

    def refresh_effects(self):
        if not self.comparison and self.submitted[0] is not None:
            frame = self.submitted[0]
            self.surfaces[0].submit(frame, self.process_frame(frame.rgb, frame.pts), self.playing)
