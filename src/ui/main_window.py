"""SIREN-VLC media playback, comparison and export workspace."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
import zipfile
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QCursor,
    QShortcut,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QImage,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMenuBar,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QStyle,
    QToolTip,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import threading

from src.audio.audio_player import AudioMasterClock
from src.filters.video_fx import VideoFXFilter
from src.live.broadcast_server import NeuralBroadcastServer
from src.live.stream_client import NeuralStreamClient
from src.subtitles.subtitle_engine import SubtitleEngine
from src.types.viewport import ViewportBounds
from src.ui.archive_export_dialog import ExportSettings, ExportWorker
from src.ui.clipper_dialog import ClipperDialog
from src.ui.comparison_library import COMPARISONS
from src.ui.equalizer_dialog import EqualizerDialog
from src.ui.live_stream_dialog import LiveStreamDialog
from src.ui.media_session import MediaSession
from src.ui.open_url_dialog import OpenURLDialog
from src.ui.osd_overlay import OSDOverlay
from src.ui.playlist_widget import PlaylistWidget
from src.ui.player_theme import PLAYER_STYLE
from src.ui.split_view import SplitComparisonView
from src.ui.telemetry_overlay import TelemetryOverlay
from src.ui.video_canvas import ContinuousVideoCanvas


def _warmup_cuda_background() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            _ = torch.zeros(1, device="cuda")
    except Exception:
        pass

class SirenPlayerWindow(QMainWindow):
    """Main window for the SIREN-VLC desktop player."""

    def __init__(
        self,
        neura_path: Optional[str] = None,
        baseline_path: Optional[str] = None,
        archive_options=(False, "pyav", "auto"),
        autoplay=True,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Siren-VLC Media Player")
        self.setAcceptDrops(True)
        self.setStyleSheet(PLAYER_STYLE)

        # Adaptive responsive sizing to fit within available display resolution
        screen = QApplication.primaryScreen()
        if screen:
            avail = screen.availableGeometry()
            w = min(1420, int(avail.width() * .94))
            h = min(940, int(avail.height() * .94))
            self.resize(w, h)
            self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)
        else:
            self.resize(1024, 640)

        # State & Engines
        self.stream_engine: Optional[StreamEngine] = None
        self.single_engine: Optional[PlayerEngine] = None
        self.container_version: int = 2
        self.active_file_path: Optional[str] = None
        self.meta: Dict[str, Any] = {}
        self.media_session = None
        self.archive_options = archive_options
        self.export_worker = None
        self.export_progress = None
        self.track_workers = set()
        self.closing = False
        self.metrics_visible = True
        self.fullscreen_metrics = False
        self.comparison_view = "split"
        self.restore_maximized = False
        self.restore_playlist = False

        # Audio Master Clock
        self.audio_clock = AudioMasterClock(self)
        self.audio_clock.playback_ended.connect(self.on_audio_ended)

        # Subtitle Engine
        self.subtitle_engine = SubtitleEngine()

        # Video Equalizer
        self.video_fx = VideoFXFilter()
        self.equalizer_dlg = EqualizerDialog(self, initial_fx=self.video_fx)
        self.equalizer_dlg.filter_changed.connect(self.on_filter_changed)
        self.equalizer_dlg.night_mode_toggled.connect(self.toggle_night_mode)

        # Baseline comparison & High-Speed Frame Cache
        self.baseline_cap: Optional[cv2.VideoCapture] = None
        self.baseline_fps: float = 24.0
        self.baseline_path: Optional[str] = baseline_path
        self.baseline_current_frame: int = -1
        self.baseline_cached_frame: Optional[np.ndarray] = None
        self.is_split_mode: bool = False

        # Siren-Cast Live Streaming State
        self.neural_stream_client: Optional[NeuralStreamClient] = None
        self.broadcast_server: Optional[NeuralBroadcastServer] = None
        self.is_live_stream: bool = False

        # Playback Timeline State
        self.is_playing: bool = False
        self.loop_mode: int = 0  # 0: Repeat All (🔁), 1: Repeat One (🔂), 2: No Repeat (➡️)
        self.current_global_time: float = 0.0
        self.total_duration: float = 12.0
        self.playback_speed: float = 1.0
        self.tone_map_mode: str = "aces"
        self.is_fullscreen: bool = False
        self.is_pip_mode: bool = False
        self.show_remaining_time: bool = False
        self.normal_geometry = self.geometry()

        # VLC A-B Loop State
        self.ab_loop_a: Optional[float] = None
        self.ab_loop_b: Optional[float] = None

        # Viewport Navigation
        self.current_viewport = ViewportBounds()
        self.current_zoom: float = 1.0

        # Performance tracking
        self.fps_frame_count: int = 0
        self.fps_start_time: float = time.perf_counter()
        self.last_fps: float = 0.0
        self._is_rendering: bool = False

        self.setup_ui()
        self.fullscreen_timer = QTimer(self, interval=40)
        self.fullscreen_timer.timeout.connect(self._update_fullscreen_chrome)

        # OSD Overlay & Examiner Telemetry HUD
        self.osd = OSDOverlay(self.view_stack)
        self.telemetry = TelemetryOverlay(self.view_stack)

        # Match the loaded video's frame rate to avoid decoding the same 4K
        # frame multiple times per presentation frame.
        self.playback_timer = QTimer(self)
        self.playback_timer.setInterval(16)
        self.playback_timer.timeout.connect(self.on_timer_tick)
        self._last_playback_tick = time.perf_counter()

        if neura_path and baseline_path:
            paths = {Path(neura_path).resolve(), Path(baseline_path).resolve()}
            title = next((pair.title for pair in COMPARISONS if paths == {pair.archive, pair.original}), None)
            self.open_comparison(baseline_path, neura_path, autoplay=autoplay, title=title)
        elif neura_path or baseline_path:
            path = neura_path or baseline_path
            self.load_media_file(path)
            self.playlist_dock.add_file(path)
            if autoplay and (self.media_session or self.stream_engine or self.single_engine or self.baseline_cap):
                self.toggle_play_pause()

    def setup_ui(self) -> None:
        central_widget = QWidget(self)
        central_widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        central_widget.installEventFilter(self)
        self.setCentralWidget(central_widget)
        self.main_layout = QVBoxLayout(central_widget)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        self.top_chrome = QWidget(central_widget)
        self.top_layout = top_layout = QVBoxLayout(self.top_chrome)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(0)
        self.main_menu = QMenuBar(self.top_chrome)
        self.main_menu.setNativeMenuBar(False)
        self.setup_menu_bar()
        top_layout.addWidget(self.main_menu)
        top_layout.addWidget(self._setup_workspace_header())
        self.main_layout.addWidget(self.top_chrome)

        # 2. Central Full Video Canvas
        self.view_stack = QStackedWidget(self)
        self.full_canvas = ContinuousVideoCanvas(self)
        self.full_canvas.viewport_changed.connect(self.on_viewport_changed)
        self.view_stack.addWidget(self.full_canvas)

        self.split_view = SplitComparisonView(self)
        self.split_view.viewport_changed.connect(self.on_viewport_changed)
        self.view_stack.addWidget(self.split_view)

        self.main_layout.addWidget(self.view_stack, stretch=1)

        self.bottom_chrome = QWidget(central_widget)
        bottom_layout = QVBoxLayout(self.bottom_chrome)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(0)

        # 3. Optional VLC Advanced Controls Bar (A-B Loop, Record, Step Frame, Snapshot)
        self.advanced_bar = QFrame()
        self.advanced_bar.setObjectName("VLCAdvancedBar")
        adv_layout = QHBoxLayout(self.advanced_bar)
        adv_layout.setContentsMargins(12, 3, 12, 3)
        adv_layout.setSpacing(6)

        self.btn_ab_loop = QPushButton("🔁 A-B Loop: OFF")
        self.btn_ab_loop.setToolTip("Click once for Point A, again for Point B to loop continuously")
        self.btn_ab_loop.clicked.connect(self.toggle_ab_loop)
        adv_layout.addWidget(self.btn_ab_loop)

        btn_step = QPushButton("🎞️ Step 1 Frame (E)")
        btn_step.setToolTip("Advance exactly 1 video frame")
        btn_step.clicked.connect(self.step_one_frame)
        adv_layout.addWidget(btn_step)

        btn_record = QPushButton("🔴 Quick Clip (Ctrl+R)")
        btn_record.setToolTip("Export GIF or WebM clip")
        btn_record.clicked.connect(self.open_clipper_dialog)
        adv_layout.addWidget(btn_record)

        btn_snap = QPushButton("📸 Snapshot (S)")
        btn_snap.setToolTip("Save a snapshot of the current video")
        btn_snap.clicked.connect(self.take_high_res_screenshot)
        adv_layout.addWidget(btn_snap)
        self.btn_loop_mode = QPushButton("Repeat all")
        self.btn_loop_mode.clicked.connect(self.cycle_loop_mode)
        adv_layout.addWidget(self.btn_loop_mode)

        adv_layout.addStretch()
        bottom_layout.addWidget(self.advanced_bar)
        self.advanced_bar.hide()  # Hidden by default, toggled via View -> Advanced Controls

        # 4. Classic VLC Bottom Control Bar
        self.bottom_bar = QFrame()
        self.bottom_bar.setObjectName("VLCBottomBar")
        bar_layout = QVBoxLayout(self.bottom_bar)
        bar_layout.setContentsMargins(12, 4, 12, 6)
        bar_layout.setSpacing(4)

        # Row 1: Timeline Scrubber + Clickable Time Displays
        row_time = QHBoxLayout()
        row_time.setSpacing(8)

        self.lbl_current_time = QLabel("00:00")
        self.lbl_current_time.setObjectName("TimeDisplay")
        row_time.addWidget(self.lbl_current_time)

        self.timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self.timeline_slider.setRange(0, 10000)
        self.timeline_slider.setValue(0)
        self.timeline_slider.setTracking(False)
        self.timeline_slider.valueChanged.connect(self.on_timeline_slider_changed)
        row_time.addWidget(self.timeline_slider, stretch=1)

        self.lbl_total_time = QLabel("00:00")
        self.lbl_total_time.setObjectName("TimeDisplay")
        self.lbl_total_time.setToolTip("Click to toggle remaining time (-)")
        self.lbl_total_time.mousePressEvent = self.on_toggle_time_display
        row_time.addWidget(self.lbl_total_time)

        bar_layout.addLayout(row_time)

        row_controls = QHBoxLayout()
        row_controls.setSpacing(7)
        self.btn_play_pause = QPushButton("Play")
        self.btn_play_pause.setObjectName("VLCPlayBtn")
        self.btn_play_pause.setMinimumWidth(84)
        self.btn_play_pause.clicked.connect(self.toggle_play_pause)
        row_controls.addWidget(self.btn_play_pause)

        def transport(text, tooltip, callback):
            button = QPushButton(text)
            button.setObjectName("Transport")
            button.setToolTip(tooltip)
            button.clicked.connect(callback)
            row_controls.addWidget(button)
            return button

        transport("-5 s", "Jump back five seconds (Left)", lambda: self.seek_relative(-5.0))
        transport("+5 s", "Jump forward five seconds (Right)", lambda: self.seek_relative(5.0))
        transport("Stop", "Stop and return to the beginning", self.stop_playback)
        row_controls.addStretch(1)

        self.lbl_hud_stats = QLabel()
        self.lbl_hud_stats.setObjectName("StatusBadge")
        row_controls.addWidget(self.lbl_hud_stats)
        row_controls.addStretch(1)
        self.btn_mute = transport("Mute", "Toggle output mute (M)", self.toggle_mute)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 125)
        self.volume_slider.setValue(100)
        self.volume_slider.setFixedWidth(74)
        self.volume_slider.setToolTip("Master volume")
        self.volume_slider.valueChanged.connect(self.on_volume_changed)
        row_controls.addWidget(self.volume_slider)
        self.lbl_vol_pct = QLabel("100%")
        self.lbl_vol_pct.setMinimumWidth(35)
        row_controls.addWidget(self.lbl_vol_pct)
        self.fullscreen_button = transport("Fullscreen", "Toggle fullscreen (F or F11)", self.toggle_fullscreen)

        bar_layout.addLayout(row_controls)
        bottom_layout.addWidget(self.bottom_bar)
        self.main_layout.addWidget(self.bottom_chrome)

        # 5. Playlist Dock (hidden by default)
        self.playlist_dock = PlaylistWidget(self)
        self.playlist_dock.file_selected.connect(self.load_media_file)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.playlist_dock)
        self.playlist_dock.hide()

    def _setup_workspace_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("WorkspaceHeader")
        row = QHBoxLayout(header)
        row.setContentsMargins(14, 9, 14, 9)
        row.setSpacing(8)
        brand = QLabel("SIREN / ZIP")
        brand.setObjectName("SirenBrand")
        row.addWidget(brand)
        row.addSpacing(10)
        identity = QVBoxLayout()
        identity.setSpacing(1)
        self.media_title = QLabel("Open a video or comparison")
        self.media_title.setObjectName("MediaTitle")
        self.media_title.setMinimumWidth(100)
        self.media_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        identity.addWidget(self.media_title)
        self.media_subtitle = QLabel()
        self.media_subtitle.setObjectName("MediaSubtitle")
        identity.addWidget(self.media_subtitle)
        row.addLayout(identity, 1)
        self.view_buttons = {}
        for mode, name, key in (("split", "Split", "1"), ("original", "Original", "2"), ("archive", ".neura", "3")):
            button = QPushButton(name)
            button.setCheckable(True)
            button.setToolTip(f"Show {name.lower()} ({key})")
            button.clicked.connect(lambda checked=False, mode=mode: self.set_comparison_view(mode))
            row.addWidget(button)
            self.view_buttons[mode] = button
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(lambda mode=mode: self.set_comparison_view(mode))
        self.metrics_button = QPushButton("Metrics")
        self.metrics_button.setCheckable(True)
        self.metrics_button.setToolTip("Show or hide comparison metrics (I)")
        self.metrics_button.clicked.connect(self._toggle_comparison_metrics)
        row.addWidget(self.metrics_button)
        self.library_button = QToolButton()
        self.library_button.setText("Library   ")
        self.library_button.setMenu(self.library_menu)
        self.library_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        row.addWidget(self.library_button)
        self.header_export_button = QPushButton("Export .neura")
        self.header_export_button.setObjectName("PrimaryAction")
        self.header_export_button.clicked.connect(self.on_export_archive)
        self.export_action.changed.connect(lambda: self.header_export_button.setEnabled(self.export_action.isEnabled()))
        self.header_export_button.setEnabled(self.export_action.isEnabled())
        row.addWidget(self.header_export_button)
        self.workspace_header = header
        QShortcut(QKeySequence("C"), self, activated=self.cycle_comparison_view)
        QShortcut(QKeySequence("I"), self, activated=self._toggle_comparison_metrics)
        QShortcut(QKeySequence("F11"), self, activated=self.toggle_fullscreen)
        self._sync_comparison_controls()
        return header

    def _sync_comparison_controls(self) -> None:
        session = self.media_session
        comparison = session is not None and session.comparison
        for mode, button in self.view_buttons.items():
            button.setVisible(comparison)
            button.setChecked(comparison and self.comparison_view == mode)
        self.metrics_button.setVisible(comparison)
        show_metrics = self.fullscreen_metrics if self.is_fullscreen else self.metrics_visible
        self.metrics_button.setChecked(comparison and show_metrics)
        if comparison:
            session.set_view_mode(self.comparison_view)
            session.dashboard.setVisible(show_metrics)
        if self.is_fullscreen:
            self._position_fullscreen_chrome()

    def set_comparison_view(self, mode) -> None:
        if self.media_session is not None and self.media_session.comparison:
            self.comparison_view = mode
            self._sync_comparison_controls()

    def cycle_comparison_view(self) -> None:
        modes = ("split", "original", "archive")
        self.set_comparison_view(modes[(modes.index(self.comparison_view) + 1) % len(modes)])

    def _toggle_comparison_metrics(self) -> None:
        if self.media_session is not None and self.media_session.comparison:
            if self.is_fullscreen:
                self.fullscreen_metrics = not self.fullscreen_metrics
            else:
                self.metrics_visible = not self.metrics_visible
            self._sync_comparison_controls()

    def _open_preset(self, preset) -> None:
        if preset.available:
            self.open_comparison(str(preset.original), str(preset.archive), autoplay=self.is_playing, title=preset.title)
        else:
            QMessageBox.information(self, preset.title, f"Locate these files to open the comparison:\n{preset.original}\n{preset.archive}")

    def setup_menu_bar(self) -> None:
        menubar = self.main_menu

        # --- &Media ---
        media_menu = menubar.addMenu("&Open")

        act_open_file = QAction("Open &File...", self)
        act_open_file.setShortcut(QKeySequence("Ctrl+O"))
        act_open_file.triggered.connect(self.on_open_file_dialog)
        media_menu.addAction(act_open_file)

        act_open_url = QAction("Open &Network Stream (YouTube / Twitch)...", self)
        act_open_url.setShortcut(QKeySequence("Ctrl+N"))
        act_open_url.triggered.connect(self.open_network_stream_dialog)
        media_menu.addAction(act_open_url)

        act_open_base = QAction("Open Split-Screen &Comparison…", self)
        act_open_base.triggered.connect(self.on_open_baseline_dialog)
        media_menu.addAction(act_open_base)
        library = media_menu.addMenu("Comparison library")
        for preset in COMPARISONS:
            action = library.addAction(preset.title)
            action.setEnabled(preset.available)
            action.triggered.connect(lambda checked=False, item=preset: self._open_preset(item))
        library.addSeparator()
        library.addAction("Open custom comparison…", lambda: self.on_open_baseline_dialog(use_current=False))
        self.library_menu = library
        media_menu.addSeparator()
        self.export_action = QAction("Export / Compress to .neura…", self)
        self.export_action.setEnabled(False)
        self.export_action.triggered.connect(self.on_export_archive)
        media_menu.addAction(self.export_action)

        media_menu.addSeparator()

        act_clip = QAction("Convert / &Clip GIF & WebM...", self)
        act_clip.setShortcut(QKeySequence("Ctrl+R"))
        act_clip.triggered.connect(self.open_clipper_dialog)
        media_menu.addAction(act_clip)

        act_share = QAction("&Save / Share WhatsApp Bundle...", self)
        act_share.setShortcut(QKeySequence("Ctrl+S"))
        act_share.triggered.connect(self.on_share_package)
        media_menu.addAction(act_share)

        media_menu.addSeparator()

        act_quit = QAction("&Quit", self)
        act_quit.setShortcut(QKeySequence("Ctrl+Q"))
        act_quit.triggered.connect(self.close)
        media_menu.addAction(act_quit)

        # --- &Playback ---
        play_menu = menubar.addMenu("&Playback")

        act_play = QAction("&Play / Pause", self)
        act_play.setShortcut(QKeySequence("Space"))
        act_play.triggered.connect(self.toggle_play_pause)
        play_menu.addAction(act_play)

        act_stop = QAction("&Stop", self)
        act_stop.triggered.connect(self.stop_playback)
        play_menu.addAction(act_stop)

        act_prev = QAction("&Previous Track", self)
        act_prev.setShortcut(QKeySequence("P"))
        act_prev.triggered.connect(self.on_play_previous)
        play_menu.addAction(act_prev)

        act_next = QAction("&Next Track", self)
        act_next.setShortcut(QKeySequence("N"))
        act_next.triggered.connect(self.on_play_next)
        play_menu.addAction(act_next)

        act_step = QAction("Step &One Frame Forward", self)
        act_step.setShortcut(QKeySequence("E"))
        act_step.triggered.connect(self.step_one_frame)
        play_menu.addAction(act_step)

        play_menu.addSeparator()

        speed_menu = play_menu.addMenu("&Speed")
        for sp in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 4.0]:
            act_sp = QAction(f"{sp}x", self)
            act_sp.triggered.connect(lambda _, s=sp: self.set_playback_speed(s))
            speed_menu.addAction(act_sp)

        # --- &Audio ---
        audio_menu = menubar.addMenu("&Audio")

        act_mute = QAction("&Mute", self)
        act_mute.setShortcut(QKeySequence("M"))
        act_mute.triggered.connect(self.toggle_mute)
        audio_menu.addAction(act_mute)

        act_night = QAction("&Night Mode (Dialogue Booster / Limiter)", self)
        act_night.setShortcut(QKeySequence("Ctrl+D"))
        act_night.setCheckable(True)
        act_night.triggered.connect(self.toggle_night_mode)
        audio_menu.addAction(act_night)

        # --- &Video ---
        video_menu = menubar.addMenu("&Video")

        act_fs = QAction("&Fullscreen", self)
        act_fs.setShortcut(QKeySequence("F"))
        act_fs.triggered.connect(self.toggle_fullscreen)
        video_menu.addAction(act_fs)

        act_pip = QAction("&Picture-in-Picture (Floating Mode)", self)
        act_pip.setShortcut(QKeySequence("Ctrl+P"))
        act_pip.triggered.connect(self.toggle_pip_mode)
        video_menu.addAction(act_pip)

        act_shot = QAction("Take &Snapshot", self)
        act_shot.setShortcut(QKeySequence("S"))
        act_shot.triggered.connect(self.take_high_res_screenshot)
        video_menu.addAction(act_shot)

        act_split = QAction("Toggle &Split Comparison View", self)
        act_split.setShortcut(QKeySequence("Ctrl+T"))
        act_split.triggered.connect(self.toggle_split_mode)
        video_menu.addAction(act_split)

        video_menu.addSeparator()

        hdr_menu = video_menu.addMenu("&HDR / Color Tone-Mapping")
        for mode, name in [
            ("aces", "ACES Filmic (HDR)"),
            ("reinhard_jodie", "Reinhard-Jodie"),
            ("reinhard", "Reinhard"),
            ("linear", "SDR Linear"),
        ]:
            act_hdr = QAction(name, self)
            act_hdr.triggered.connect(lambda _, m=mode, n=name: self.set_tone_mapping(m, n))
            hdr_menu.addAction(act_hdr)

        # --- &Subtitle ---
        sub_menu = menubar.addMenu("&Subtitle")

        act_add_sub = QAction("&Add Subtitle File...", self)
        act_add_sub.triggered.connect(self.on_open_subtitles_dialog)
        sub_menu.addAction(act_add_sub)

        # --- &Tools ---
        tools_menu = menubar.addMenu("&Tools")

        act_eq = QAction("&Effects and Filters / Equalizer", self)
        act_eq.setShortcut(QKeySequence("Ctrl+E"))
        act_eq.triggered.connect(self.toggle_equalizer)
        tools_menu.addAction(act_eq)

        act_telem = QAction("Examiner &Telemetry HUD", self)
        act_telem.setShortcut(QKeySequence("F12"))
        act_telem.triggered.connect(self.toggle_telemetry)
        tools_menu.addAction(act_telem)

        # --- &View ---
        view_menu = menubar.addMenu("&View")

        act_adv = QAction("&Advanced Controls Toolbar", self)
        act_adv.setCheckable(True)
        act_adv.setChecked(False)
        act_adv.triggered.connect(lambda v: self.advanced_bar.setVisible(v))
        view_menu.addAction(act_adv)

        act_list = QAction("&Playlist", self)
        act_list.setShortcut(QKeySequence("Ctrl+L"))
        act_list.triggered.connect(self.toggle_playlist)
        view_menu.addAction(act_list)

        # --- &Help ---
        help_menu = menubar.addMenu("&Help")

        act_about = QAction("&About Siren-VLC", self)
        act_about.triggered.connect(self.show_about_dialog)
        help_menu.addAction(act_about)

    # --- Drag and Drop File Support ---

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls:
            filepath = urls[0].toLocalFile()
            suffix = Path(filepath).suffix.lower()
            if len(urls) == 2:
                paths = [url.toLocalFile() for url in urls]
                archives = [path for path in paths if Path(path).suffix.lower() == ".neura"]
                if len(archives) == 1:
                    original = next(path for path in paths if path != archives[0])
                    if Path(original).suffix.lower() in (".mp4", ".mkv", ".avi", ".mov", ".webm"):
                        self.open_comparison(original, archives[0], autoplay=True)
                        return
            if suffix in (".srt", ".vtt"):
                if self.subtitle_engine.load_file(filepath):
                    self.osd.show_notification(f"💬 Subtitles Loaded: {os.path.basename(filepath)}")
                    self.render_frame_at_time(self.current_global_time)
            elif suffix in (".neura", ".mp4", ".mkv", ".avi", ".mov", ".webm"):
                self.load_media_file(filepath)
                self.playlist_dock.add_file(filepath)
                if not self.is_playing:
                    self.toggle_play_pause()

    # --- Keyboard Shortcuts ---

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        modifiers = event.modifiers()

        if key == Qt.Key.Key_Space:
            self.toggle_play_pause()
        elif key == Qt.Key.Key_Left:
            dt = 1.0 if modifiers & Qt.KeyboardModifier.ShiftModifier else 5.0
            self.seek_relative(-dt)
        elif key == Qt.Key.Key_Right:
            dt = 1.0 if modifiers & Qt.KeyboardModifier.ShiftModifier else 5.0
            self.seek_relative(+dt)
        elif key == Qt.Key.Key_Up:
            self.adjust_volume(+5)
        elif key == Qt.Key.Key_Down:
            self.adjust_volume(-5)
        elif key in (Qt.Key.Key_F, Qt.Key.Key_F11):
            self.toggle_fullscreen()
        elif key == Qt.Key.Key_M:
            self.toggle_mute()
        elif key == Qt.Key.Key_S:
            self.take_high_res_screenshot()
        elif key == Qt.Key.Key_E:
            self.step_one_frame()
        elif key == Qt.Key.Key_P:
            self.toggle_playlist()
        elif key == Qt.Key.Key_F12:
            self.toggle_telemetry()
        elif key == Qt.Key.Key_Escape:
            if self.is_fullscreen:
                self.toggle_fullscreen()
            elif self.is_pip_mode:
                self.toggle_pip_mode()
        else:
            super().keyPressEvent(event)

    # --- Advanced Features: A-B Loop & Frame Stepping ---

    def toggle_ab_loop(self) -> None:
        """3-State VLC A-B Loop: Set A -> Set B -> Clear."""
        if self.ab_loop_a is None:
            self.ab_loop_a = self.current_global_time
            self.btn_ab_loop.setText(f"🔁 A: {self.ab_loop_a:.1f}s -> B")
            self.btn_ab_loop.setObjectName("ActiveToggleBtn")
            self.osd.show_notification(f"🔁 A-B Loop: Point A set ({self.ab_loop_a:.2f}s)")
        elif self.ab_loop_b is None:
            self.ab_loop_b = self.current_global_time
            if self.ab_loop_b <= self.ab_loop_a:
                self.ab_loop_b = self.ab_loop_a + 2.0
            self.btn_ab_loop.setText(f"🔁 [{self.ab_loop_a:.1f}s - {self.ab_loop_b:.1f}s]")
            self.osd.show_notification(f"🔁 A-B Loop: Active [{self.ab_loop_a:.2f}s - {self.ab_loop_b:.2f}s]")
        else:
            self.ab_loop_a = None
            self.ab_loop_b = None
            self.btn_ab_loop.setText("🔁 A-B Loop: OFF")
            self.btn_ab_loop.setObjectName("")
            self.osd.show_notification("🔁 A-B Loop: Cleared")
        self.style().polish(self.btn_ab_loop)

    def step_one_frame(self) -> None:
        """Step forward exactly one frame."""
        if self.is_playing:
            self.toggle_play_pause()
        fps = self.media_session.fps if self.media_session else self.baseline_fps
        dt = 1.0 / max(1.0, fps or 1.0)
        self.seek_relative(dt)
        self.osd.show_notification(f"🎞️ Step +1 Frame ({self.current_global_time:.3f}s)")

    def cycle_loop_mode(self) -> None:
        self.loop_mode = (self.loop_mode + 1) % 3
        names = ("Repeat all", "Repeat one", "Repeat off")
        self.btn_loop_mode.setText(names[self.loop_mode])
        self.osd.show_notification(names[self.loop_mode])

    def on_toggle_time_display(self, event) -> None:
        self.show_remaining_time = not self.show_remaining_time
        self.render_frame_at_time(self.current_global_time)

    # --- Dialog Openers ---

    def open_clipper_dialog(self) -> None:
        dlg = ClipperDialog(
            self,
            get_current_time_cb=lambda: self.current_global_time,
            get_video_path_cb=lambda: self.baseline_path or self.active_file_path,
        )
        dlg.exec()

    def open_network_stream_dialog(self) -> None:
        dlg = LiveStreamDialog(self, broadcast_server_ref=self.broadcast_server)
        if dlg.exec():
            if dlg.stream_mode == "siren_cast":
                if dlg.resolved_stream_url:
                    self.connect_live_neural_stream(dlg.resolved_stream_url)
            elif dlg.resolved_stream_url:
                self.load_media_file(dlg.resolved_stream_url)
                if dlg.resolved_title:
                    self.osd.show_notification(f"🌐 Stream: {dlg.resolved_title[:24]}")

    def connect_live_neural_stream(self, ws_url: str) -> None:
        """Connect to real-time Siren-Cast neural stream over WebSockets."""
        try:
            import torch
            # Stop existing media engines
            self.stop_playback()
            self._remove_media_session()
            self.export_action.setEnabled(False)
            self._sync_comparison_controls()
            self.media_title.setText("Siren-Cast")
            self.media_title.setToolTip(ws_url)
            self.media_subtitle.setText("Live stream")
            if self.stream_engine is not None:
                self.stream_engine.close()
                self.stream_engine = None
            if self.single_engine is not None:
                self.single_engine = None
            if self.baseline_cap is not None:
                self.baseline_cap.release()
                self.baseline_cap = None

            if self.neural_stream_client is not None:
                self.neural_stream_client.stop()

            self.is_live_stream = True
            self.active_file_path = ws_url
            self.total_duration = 0.0
            self.current_global_time = 0.0

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.neural_stream_client = NeuralStreamClient(
                url=ws_url,
                device=device,
                auto_reconnect=True,
            )
            self.neural_stream_client.start()

            # Start playback timer for live 60 FPS rendering
            self.is_playing = True
            self._last_playback_tick = time.perf_counter()
            self.btn_play_pause.setText("Pause")
            self.playback_timer.start()

            self.osd.show_notification("🔴 Connected to Siren-Cast Live Stream!")
            self.setWindowTitle(f"🔴 LIVE Siren-Cast ({ws_url}) - Siren-VLC")
        except Exception as e:
            QMessageBox.critical(self, "Live Stream Error", f"Could not connect to Siren-Cast stream:\n{e}")

    def show_about_dialog(self) -> None:
        QMessageBox.about(
            self,
            "About Siren-VLC",
            "<h3>⚡ Siren-VLC 2.0</h3>"
            "<p><b>Lead Architect:</b> Vandan Patel</p>"
            "<p>The Universal Implicit Neural Media Player with authentic VideoLAN VLC design.</p>"
            "<ul>"
            "<li>Continuous Spatio-Temporal Calculus</li>"
            "<li>Zero-Drift Hardware Master Clock A/V Sync</li>"
            "<li>Asynchronous Double-Buffered CUDA Prefetching</li>"
            "<li>400X Infinite Continuous Analytical Zoom</li>"
            "<li>10-Bit SMPTE ST.2084 PQ & ACES Filmic HDR</li>"
            "<li>A-B Looping, One-Click GIF/WebM Clipper & Direct YouTube Streaming</li>"
            "</ul>"
            "<p>Licensed under MIT Open Source.</p>",
        )

    # --- Media Loading Handlers ---

    def on_open_file_dialog(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Open Media File", "", "Siren & Video Files (*.neura *.mp4 *.mkv *.avi *.mov *.webm);;All Files (*)"
        )
        if filepath:
            self.load_media_file(filepath)
            self.playlist_dock.add_file(filepath)

    def on_open_subtitles_dialog(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Open Subtitles", "", "Subtitle Files (*.srt *.vtt);;All Files (*)"
        )
        if filepath:
            if self.subtitle_engine.load_file(filepath):
                self.osd.show_notification(f"💬 Subtitles: {os.path.basename(filepath)}")
                self.render_frame_at_time(self.current_global_time)

    def on_open_baseline_dialog(self, *, use_current=True) -> None:
        active = (self.active_file_path or "") if use_current else ""
        suffix = Path(active).suffix.lower()
        archive = active if suffix == ".neura" and os.path.isfile(active) else ""
        original = active if suffix in (".mp4", ".mkv", ".avi", ".mov", ".webm") and os.path.isfile(active) else ""
        if not original:
            original, _ = QFileDialog.getOpenFileName(
                self, "Choose the original video", str(Path(active).parent) if active else "",
                "Video files (*.mp4 *.mkv *.avi *.mov *.webm)")
        if not original:
            return
        if not archive:
            archive, _ = QFileDialog.getOpenFileName(
                self, "Choose the .neura archive", str(Path(original).parent), "Siren-Zip (*.neura)")
        if archive:
            self.open_comparison(original, archive)

    def contextMenuEvent(self, event) -> None:
        menu = QMenu(self)
        menu.addAction("Open media…", self.on_open_file_dialog)
        menu.addAction("Open split-screen comparison…", self.on_open_baseline_dialog)
        if self.export_action.isEnabled():
            menu.addAction(self.export_action)
        menu.exec(event.globalPos())

    def open_comparison(self, original, archive, autoplay=False, title=None) -> None:
        if Path(archive).suffix.lower() != ".neura" and Path(original).suffix.lower() == ".neura":
            original, archive = archive, original
        if Path(archive).suffix.lower() != ".neura" or Path(original).suffix.lower() == ".neura":
            QMessageBox.warning(self, "Open comparison", "Choose an original video and its .neura archive.")
            return
        self._open_media_session((original, archive), title=title)
        if autoplay:
            self.media_session.toggle()

    def _remove_media_session(self) -> None:
        if self.media_session is not None:
            self.media_session.dispose()
            self.view_stack.removeWidget(self.media_session)
            self.media_session.deleteLater()
            self.media_session = None
        self.is_split_mode = False
        self.view_stack.setCurrentIndex(0)

    def _open_media_session(self, paths, *, title=None) -> None:
        self._remove_media_session()
        self.playback_timer.stop()
        self.audio_clock.cleanup()
        if self.neural_stream_client is not None:
            self.neural_stream_client.stop()
            self.neural_stream_client = None
        self.is_live_stream = False
        if self.stream_engine is not None:
            self.stream_engine.close()
            self.stream_engine = None
        self.single_engine = None
        if self.baseline_cap is not None:
            self.baseline_cap.release()
            self.baseline_cap = None
        self.active_file_path = str(paths[-1])
        self.media_title.setText(title or Path(paths[0]).stem.replace("_", " "))
        self.media_title.setToolTip(str(paths[0]))
        self.media_subtitle.setText("Synchronized comparison" if len(paths) == 2 else Path(paths[0]).suffix.upper().lstrip("."))
        self.current_global_time = self.total_duration = 0.
        self.ab_loop_a = self.ab_loop_b = None
        self._session_playing(False)
        self._session_position(0., 0.)
        self.lbl_hud_stats.setText("Loading video…")
        self.export_action.setEnabled(Path(paths[0]).suffix.lower() in (".mp4", ".mkv") and self.export_worker is None)
        session = MediaSession(paths, self.archive_options, self, self._process_local_frame, self.view_stack)
        self.media_session = session
        self.is_split_mode = session.comparison
        self.view_stack.addWidget(session)
        self.view_stack.setCurrentWidget(session)
        session.set_fullscreen(self.top_layout if self.is_fullscreen else None)
        self._sync_comparison_controls()
        for worker in session.workers:
            self.track_workers.add(worker)
            worker.finished.connect(self._track_finished)
        session.set_volume(self.volume_slider.value() / 100, night=self.audio_clock.is_night_mode)
        session.set_speed(self.playback_speed)
        session.position_changed.connect(self._session_position)
        session.playing_changed.connect(self._session_playing)
        session.status_changed.connect(self.lbl_hud_stats.setText)
        session.failed.connect(lambda _: self.lbl_hud_stats.setText("Media could not be opened"))
        session.finished.connect(self._session_finished)
        session.fullscreen_requested.connect(self.toggle_fullscreen)

    def _track_finished(self) -> None:
        self.track_workers.discard(self.sender())

    def _process_local_frame(self, rgb, seconds):
        return np.ascontiguousarray(self.subtitle_engine.render_overlay(self.video_fx.apply(rgb), current_sec=seconds))

    def _session_position(self, seconds, duration) -> None:
        self.current_global_time, self.total_duration = seconds, duration
        if not self.timeline_slider.isSliderDown():
            self.timeline_slider.blockSignals(True)
            self.timeline_slider.setValue(round(10000 * min(1., seconds / duration)) if duration else 0)
            self.timeline_slider.blockSignals(False)
        remaining = max(0., duration - seconds)
        shown = remaining if self.show_remaining_time else duration
        self.lbl_current_time.setText(f"{int(seconds // 60):02d}:{int(seconds % 60):02d}")
        self.lbl_total_time.setText(f"{'-' if self.show_remaining_time else ''}{int(shown // 60):02d}:{int(shown % 60):02d}")
        if self.media_session and self.media_session.playing and self.ab_loop_b is not None and seconds >= self.ab_loop_b:
            self.media_session.seek(self.ab_loop_a, resume=True)

    def _session_playing(self, playing) -> None:
        self.is_playing = playing
        self.btn_play_pause.setText("Pause" if playing else "Play")

    def _session_finished(self) -> None:
        if self.loop_mode == 1:
            self.media_session.seek(0., resume=True)
        elif self.loop_mode == 0 and not self.media_session.comparison:
            self._play_adjacent(self.playlist_dock.get_next_file(), resume=True)

    def _export_source(self):
        if self.media_session and self.media_session.comparison:
            return str(self.media_session.workers[0].path)
        return self.active_file_path or ""

    def on_export_archive(self) -> None:
        source = Path(self._export_source())
        if self.export_worker is not None or source.suffix.lower() not in (".mp4", ".mkv") or not source.is_file():
            return
        dialog = ExportSettings(source, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        worker = ExportWorker(source, dialog.destination, dialog.quality.value(), dialog.speed.value(), self,
                              encoder=dialog.encoder.currentData())
        self.export_worker = worker
        self.export_action.setEnabled(False)
        progress = QProgressDialog("Checking source…", "Cancel", 0, 100, self)
        progress.setWindowTitle("Exporting .neura")
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        self.export_progress = progress
        progress.canceled.connect(worker.stop_requested.set)
        worker.progress.connect(self._on_export_progress)
        worker.failed.connect(self._on_export_failed)
        worker.cancelled.connect(self._on_export_cancelled)
        worker.completed.connect(self._on_export_completed)
        worker.finished.connect(self._on_export_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_export_progress(self, value, label) -> None:
        if self.export_progress and self.export_worker and not self.export_worker.stop_requested.is_set():
            self.export_progress.setLabelText(label)
            self.export_progress.setValue(value)

    def _hide_export_progress(self) -> None:
        if self.export_progress is not None:
            self.export_progress.hide()
            self.export_progress.deleteLater()
            self.export_progress = None

    def _on_export_failed(self, message) -> None:
        self._hide_export_progress()
        if not self.closing:
            QMessageBox.warning(self, "Archive export failed", message)

    def _on_export_cancelled(self) -> None:
        self._hide_export_progress()
        if not self.closing:
            self.statusBar().showMessage("Archive export cancelled.", 4000)

    def _on_export_completed(self, destination, size) -> None:
        self._hide_export_progress()
        if self.closing:
            return
        source = str(self.export_worker.source)
        box = QMessageBox(QMessageBox.Icon.Information, "Archive complete",
                          f"{destination.name}\n{size:,} bytes", parent=self)
        compare = box.addButton("Open comparison", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() == compare:
            self.open_comparison(source, str(destination))

    def _on_export_finished(self) -> None:
        self.export_worker = None
        self.export_action.setEnabled(Path(self._export_source()).suffix.lower() in (".mp4", ".mkv"))

    def load_media_file(self, filepath: str) -> None:
        """Universal loader for .neura 2.0, .neura 1.0, and standard MP4/MKV files."""
        suffix = Path(filepath).suffix.lower()
        if os.path.isfile(filepath) and (suffix != ".neura" or zipfile.is_zipfile(filepath)):
            self._open_media_session((filepath,))
            return
        try:
            self._remove_media_session()
            self.export_action.setEnabled(False)
            self._sync_comparison_controls()
            self.media_title.setText(Path(filepath).stem.replace("_", " "))
            self.media_title.setToolTip(filepath)
            self.media_subtitle.setText("Legacy media")
            self.playback_timer.stop()
            self._session_playing(False)
            self.audio_clock.cleanup()
            if self.neural_stream_client is not None:
                self.neural_stream_client.stop()
                self.neural_stream_client = None
                self.is_live_stream = False

            self.active_file_path = filepath
            if suffix == ".neura":
                from src.player.engine import PlayerEngine
                from src.player.neura_reader import NeuraReader
                from src.streaming.stream_engine import StreamEngine

                # Release any baseline video if not in split mode
                if not self.is_split_mode and self.baseline_cap is not None:
                    self.baseline_cap.release()
                    self.baseline_cap = None

                ver = NeuraReader.detect_version(filepath)
                self.container_version = ver

                if ver == 2:
                    if self.stream_engine is not None:
                        self.stream_engine.close()
                    self.stream_engine = StreamEngine(filepath, device="cuda")
                    self.single_engine = None
                    self.meta = self.stream_engine.header._asdict()
                    self.total_duration = float(self.stream_engine.header.total_duration)
                    self.playback_timer.setInterval(
                        max(1, round(1000.0 / self.stream_engine.header.base_fps))
                    )

                    audio_bytes, codec_id, s_rate, ch = self.stream_engine.reader.get_audio_payload()
                    codec_str = "aac" if codec_id == 1 else ("opus" if codec_id == 2 else "mp3")
                    self.audio_clock.load_audio_data(audio_bytes, codec_type=codec_str)

                    size_mb = os.path.getsize(filepath) / (1024.0 * 1024.0)
                    w = self.stream_engine.header.native_width
                    h = self.stream_engine.header.native_height
                    self.tone_map_mode = "aces" if self.stream_engine.is_hdr else "linear"
                    self.osd.show_notification(f"🎬 Loaded .neura 2.0 ({w}x{h} | {size_mb:.2f} MB)")
                else:
                    model, meta = NeuraReader.load(filepath, device="cuda")
                    self.single_engine = PlayerEngine(model, meta, device="cuda")
                    if self.stream_engine is not None:
                        self.stream_engine.close()
                        self.stream_engine = None
                    self.meta = meta
                    self.total_duration = float(meta.get("frame_count", 96) / meta.get("fps", 24.0))
                    self.osd.show_notification(f"🎬 Loaded .neura 1.0 ({meta.get('file_size_kb', 0):.1f} KB)")
            else:
                # Standard video file (.mp4, .mkv, .avi, .mov, etc.)
                if self.stream_engine is not None:
                    self.stream_engine.close()
                    self.stream_engine = None
                self.single_engine = None
                if self.is_split_mode:
                    self.is_split_mode = False
                    self.view_stack.setCurrentIndex(0)
                # Opening a standalone source must replace audio from a
                # previously loaded .neura or other video.
                self.audio_clock.load_audio_file(filepath)
                self.load_baseline_video(filepath)
                self.osd.show_notification(f"🎬 Loaded: {os.path.basename(filepath)}")

            self.current_global_time = 0.0
            self.render_frame_at_time(0.0)
        except Exception as e:
            QMessageBox.critical(self, "Error Loading Media", f"Could not load media:\n{e}")

    def load_baseline_video(self, filepath: str) -> None:
        try:
            if self.baseline_cap is not None:
                self.baseline_cap.release()
            self.baseline_cap = cv2.VideoCapture(filepath)
            if self.baseline_cap.isOpened():
                self.baseline_fps = float(self.baseline_cap.get(cv2.CAP_PROP_FPS) or 24.0)
                self.playback_timer.setInterval(max(1, round(1000.0 / self.baseline_fps)))
                fc = float(self.baseline_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 100.0)
                self.total_duration = fc / self.baseline_fps
                self.baseline_path = filepath
                self.baseline_current_frame = -1
                self.baseline_cached_frame = None

                # Load embedded audio from baseline video only if audio is not already loaded
                if not self.audio_clock.is_loaded:
                    self.audio_clock.load_audio_file(filepath)

                self.render_frame_at_time(self.current_global_time)
        except Exception as e:
            QMessageBox.warning(self, "Warning", f"Could not load baseline video:\n{e}")

    def get_baseline_frame_at_time(self, t_sec: float) -> Optional[np.ndarray]:
        """Decode baseline video, avoiding expensive seeks for nearby frames."""
        if self.baseline_cap is None or not self.baseline_cap.isOpened():
            return None

        target_frame = int(round(t_sec * self.baseline_fps))
        total_frames = int(self.baseline_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1000000)
        target_frame = max(0, min(total_frames - 1, target_frame))

        # 1. Reuse already decoded frame if at same timestamp (0.0 ms)
        if target_frame == self.baseline_current_frame and self.baseline_cached_frame is not None:
            return self.baseline_cached_frame

        # A slow tick can skip frames. Discard nearby intermediates without a
        # keyframe seek, which is expensive for 4K AV1 sources.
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

        # 3. Seeking / Timeline jumping
        self.baseline_cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, bgr = self.baseline_cap.read()
        if ret and bgr is not None:
            self.baseline_current_frame = target_frame
            self.baseline_cached_frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return self.baseline_cached_frame

        return None

    # --- UI Toggles & Actions ---

    def eventFilter(self, watched, event):
        if (self.is_fullscreen and watched is self.centralWidget()
                and event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest)):
            self._position_fullscreen_chrome()
        return super().eventFilter(watched, event)

    def _position_fullscreen_chrome(self) -> None:
        area = self.centralWidget().rect()
        for bar, bottom in ((self.top_chrome, False), (self.bottom_chrome, True)):
            height = bar.sizeHint().height()
            bar.setGeometry(0, area.height() - height if bottom else 0, area.width(), height)
            bar.raise_()

    def _update_fullscreen_chrome(self) -> None:
        central = self.centralWidget()
        now = time.monotonic()
        cursor = QCursor.pos()
        moved = cursor != self.fullscreen_cursor
        if moved:
            self.fullscreen_cursor = cursor
            self.fullscreen_last_motion = now
        if QApplication.activePopupWidget() or QApplication.activeModalWidget():
            central.unsetCursor()
            return

        point = central.mapFromGlobal(cursor)
        inside = central.rect().contains(point)
        near_edges = point.y() < 24, point.y() >= central.height() - 24
        dragging = self.timeline_slider.isSliderDown() or self.volume_slider.isSliderDown()
        for index, (bar, near) in enumerate(zip((self.top_chrome, self.bottom_chrome), near_edges)):
            over_bar = not bar.isHidden() and bar.geometry().contains(point)
            if (inside and (over_bar or moved and near)) or (index == 1 and dragging):
                self.fullscreen_bar_seen[index] = now
                if bar.isHidden():
                    self._position_fullscreen_chrome()
                    bar.show()
            elif now - self.fullscreen_bar_seen[index] >= .25:
                bar.hide()

        idle = inside and now - self.fullscreen_last_motion >= 1.8
        if idle and self.top_chrome.isHidden() and self.bottom_chrome.isHidden():
            central.setCursor(Qt.CursorShape.BlankCursor)
        else:
            central.unsetCursor()

    def toggle_fullscreen(self) -> None:
        if self.is_pip_mode:
            self.toggle_pip_mode()
        self.is_fullscreen = not self.is_fullscreen
        if self.is_fullscreen:
            self.restore_maximized = self.isMaximized()
            self.restore_playlist = self.playlist_dock.isVisible()
            self.playlist_dock.hide()
            for bar in (self.top_chrome, self.bottom_chrome):
                self.main_layout.removeWidget(bar)
                bar.hide()
            self.fullscreen_button.setText("Exit fullscreen")
            self.fullscreen_metrics = False
            self.fullscreen_cursor = QCursor.pos()
            self.fullscreen_last_motion = time.monotonic()
            self.fullscreen_bar_seen = [0., 0.]
            self.osd.hide()
            self.showFullScreen()
            self._position_fullscreen_chrome()
            self.fullscreen_timer.start()
        else:
            self.fullscreen_timer.stop()
            self.centralWidget().unsetCursor()
            self.main_layout.insertWidget(0, self.top_chrome)
            self.main_layout.addWidget(self.bottom_chrome)
            self.top_chrome.show()
            self.bottom_chrome.show()
            self.playlist_dock.setVisible(self.restore_playlist)
            self.fullscreen_button.setText("Fullscreen")
            if self.restore_maximized:
                self.showMaximized()
            else:
                self.showNormal()
        if self.media_session:
            self.media_session.set_fullscreen(self.top_layout if self.is_fullscreen else None)
        self._sync_comparison_controls()
        self.centralWidget().setFocus()

    def toggle_pip_mode(self) -> None:
        """Toggle True Borderless Picture-in-Picture floating mode."""
        if self.is_fullscreen:
            self.toggle_fullscreen()
        self.is_pip_mode = not self.is_pip_mode
        if self.is_pip_mode:
            self.normal_geometry = self.geometry()
            self.top_chrome.hide()
            self.bottom_chrome.hide()
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
            self.resize(480, 270)
            self.show()
            self.osd.show_notification("📌 Picture-in-Picture Mode: ON")
        else:
            self.setWindowFlags(Qt.WindowType.Window)
            self.top_chrome.show()
            self.bottom_chrome.show()
            self.setGeometry(self.normal_geometry)
            self.show()
            self.osd.show_notification("📌 Picture-in-Picture Mode: OFF")

    def toggle_night_mode(self, enabled: bool) -> None:
        self.audio_clock.set_night_mode(enabled)
        if self.media_session:
            self.media_session.set_volume(self.volume_slider.value() / 100, night=enabled)
        state_str = "ON (Voice Boost + Limiter)" if enabled else "OFF"
        self.osd.show_notification(f"🌙 Night Mode: {state_str}")

    def set_tone_mapping(self, mode: str, name: str) -> None:
        self.tone_map_mode = mode
        self.osd.show_notification(f"🎨 Color: {name}")
        self.render_frame_at_time(self.current_global_time)

    def set_playback_speed(self, speed: float) -> None:
        self.playback_speed = float(speed)
        if self.media_session:
            self.media_session.set_speed(self.playback_speed)
        self.osd.show_notification(f"⚡ Speed: {self.playback_speed:.2f}x")

    def toggle_playlist(self) -> None:
        if self.is_fullscreen:
            self.restore_playlist = not self.restore_playlist
        else:
            self.playlist_dock.setVisible(not self.playlist_dock.isVisible())

    def toggle_equalizer(self) -> None:
        self.equalizer_dlg.show()
        self.equalizer_dlg.raise_()

    def toggle_telemetry(self) -> None:
        if self.media_session and self.media_session.dashboard:
            self._toggle_comparison_metrics()
            return
        is_vis = self.telemetry.isVisible()
        self.telemetry.setVisible(not is_vis)
        state_str = "ON" if not is_vis else "OFF"
        self.osd.show_notification(f"🔬 Examiner Telemetry: {state_str}")
        self.render_frame_at_time(self.current_global_time)

    def on_filter_changed(self, fx: VideoFXFilter) -> None:
        self.video_fx = fx
        self.render_frame_at_time(self.current_global_time)

    def on_play_next(self) -> None:
        self._play_adjacent(self.playlist_dock.get_next_file(), resume=self.is_playing)

    def on_play_previous(self) -> None:
        self._play_adjacent(self.playlist_dock.get_previous_file(), resume=self.is_playing)

    def _play_adjacent(self, path, *, resume) -> None:
        if path:
            self.load_media_file(path)
            if resume and not self.is_playing:
                self.toggle_play_pause()

    def on_share_package(self) -> None:
        if not self.active_file_path or not self.active_file_path.endswith(".neura"):
            QMessageBox.information(self, "Share Package", "Please load an active .neura container first.")
            return

        zip_path, _ = QFileDialog.getSaveFileName(
            self, "Save WhatsApp / Cold-Storage Bundle", "cinema_whatsapp_bundle.zip", "ZIP Archives (*.zip)"
        )
        if zip_path:
            from src.sharing.share_packer import SharePacker
            res = SharePacker.create_share_bundle(self.active_file_path, zip_path, platform="whatsapp")
            QMessageBox.information(
                self,
                "WhatsApp Bundle Created",
                f"Bundle saved to: {os.path.basename(zip_path)}\n"
                f"Bundle Size: {res['bundle_size_mb']:.2f} MB\n"
                f"Status: {res['compliance']['status']}\n\n"
                "You can now attach this ZIP directly in WhatsApp or Telegram!",
            )

    # --- Viewport Navigation Handlers ---

    def on_viewport_changed(self, viewport: ViewportBounds, zoom: float) -> None:
        self.current_viewport = viewport
        self.current_zoom = zoom
        self.render_frame_at_time(self.current_global_time)

    def toggle_split_mode(self) -> None:
        if self.media_session and self.media_session.comparison:
            self.load_media_file(self.active_file_path)
        else:
            self.on_open_baseline_dialog()

    # --- Audio Controls ---

    def toggle_mute(self) -> None:
        self.volume_slider.setValue(100 if self.volume_slider.value() == 0 else 0)

    def adjust_volume(self, delta: int) -> None:
        curr = self.volume_slider.value()
        new_val = max(0, min(125, curr + delta))
        self.volume_slider.setValue(new_val)
        self.osd.show_notification(f"🔊 Volume: {new_val}%")

    def on_volume_changed(self, val: int) -> None:
        vol = val / 100.0
        self.audio_clock.set_volume(vol)
        if self.media_session:
            self.media_session.set_volume(vol)
        self.btn_mute.setText("Unmute" if val == 0 else "Mute")
        self.lbl_vol_pct.setText(f"{val}%")

    # --- Playback Logic ---

    def toggle_play_pause(self) -> None:
        if self.media_session:
            self.media_session.toggle()
            return
        if self.is_playing:
            self.is_playing = False
            self.playback_timer.stop()
            self.audio_clock.pause()
            self.btn_play_pause.setText("▶ Play")
            self.osd.show_notification("⏸ Paused")
        else:
            if self.stream_engine is None and self.single_engine is None and self.baseline_cap is None:
                QMessageBox.information(self, "Open Media", "Please open a media file or stream first.")
                return
            self.is_playing = True
            self._last_playback_tick = time.perf_counter()
            self.audio_clock.play()
            self.playback_timer.start()
            self.btn_play_pause.setText("⏸ Pause")
            self.osd.show_notification("▶ Playing")

    def stop_playback(self) -> None:
        if self.media_session:
            self.media_session.seek(0., resume=False)
            self.media_session.wants_play = False
            return
        self.is_playing = False
        self.playback_timer.stop()
        self.audio_clock.stop()
        self.current_global_time = 0.0
        self.timeline_slider.setValue(0)
        self.btn_play_pause.setText("▶ Play")
        self.render_frame_at_time(0.0)
        self.osd.show_notification("⏹ Stopped")

    def seek_relative(self, delta_sec: float) -> None:
        if self.media_session:
            self.media_session.seek(self.current_global_time + delta_sec)
            return
        new_time = max(0.0, min(self.total_duration, self.current_global_time + delta_sec))
        self.current_global_time = new_time
        self.audio_clock.seek(new_time)
        self.render_frame_at_time(new_time)
        sign = "+" if delta_sec > 0 else ""
        self.osd.show_notification(f"⏩ Seek {sign}{delta_sec:.1f}s")

    def on_timeline_slider_changed(self, value: int) -> None:
        alpha = value / 10000.0
        if self.media_session:
            self.media_session.seek(alpha * self.total_duration)
            return
        t_target = alpha * max(0.001, self.total_duration)
        self.current_global_time = t_target
        self.audio_clock.seek(t_target)
        self.render_frame_at_time(t_target)

    def on_audio_ended(self) -> None:
        if self.loop_mode == 1:  # Repeat One
            self.current_global_time = 0.0
            self.audio_clock.seek(0.0)
            if self.is_playing:
                self.audio_clock.play()
        elif self.loop_mode == 0:  # Repeat All
            self.on_play_next()
        else:  # No Repeat
            self.stop_playback()

    def on_timer_tick(self) -> None:
        if not self.is_playing or self._is_rendering:
            return
        now = time.perf_counter()
        elapsed = min(0.5, max(0.0, now - self._last_playback_tick))
        self._last_playback_tick = now

        # Handle A-B Loop boundary
        if self.ab_loop_a is not None and self.ab_loop_b is not None:
            if self.current_global_time >= self.ab_loop_b or self.current_global_time < self.ab_loop_a:
                self.current_global_time = self.ab_loop_a
                self.audio_clock.seek(self.ab_loop_a)

        if self.audio_clock.is_loaded:
            t_master = self.audio_clock.get_master_time()
            if t_master > 0.0 or not self.audio_clock.is_playing():
                self.current_global_time = t_master
            else:
                dt = elapsed * self.playback_speed
                self.current_global_time += dt
        else:
            dt = elapsed * self.playback_speed
            self.current_global_time += dt

        if self.current_global_time > self.total_duration:
            self.on_audio_ended()
            return

        alpha = min(1.0, max(0.0, self.current_global_time / max(0.001, self.total_duration)))
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setValue(int(alpha * 10000))
        self.timeline_slider.blockSignals(False)

        self._is_rendering = True
        try:
            self.render_frame_at_time(self.current_global_time)
        finally:
            self._is_rendering = False

    # --- Frame Rendering ---

    def render_frame_at_time(self, t_sec: float) -> None:
        if self.media_session:
            self._session_position(self.media_session.position, self.media_session.duration)
            self.media_session.refresh_effects()
            return
        target_widget = self.split_view if self.is_split_mode else self.full_canvas
        w = max(128, target_widget.width())
        h = max(72, target_widget.height())

        # Formatted Time Display (e.g. 01:24 and -02:45)
        curr_m, curr_s = int(t_sec // 60), int(t_sec % 60)
        self.lbl_current_time.setText(f"{curr_m:02d}:{curr_s:02d}")

        if self.show_remaining_time:
            rem = max(0.0, self.total_duration - t_sec)
            rem_m, rem_s = int(rem // 60), int(rem % 60)
            self.lbl_total_time.setText(f"-{rem_m:02d}:{rem_s:02d}")
        else:
            tot_m, tot_s = int(self.total_duration // 60), int(self.total_duration % 60)
            self.lbl_total_time.setText(f"{tot_m:02d}:{tot_s:02d}")

        if self.is_live_stream and self.neural_stream_client is not None:
            raw_rgb, tel = self.neural_stream_client.render_frame(
                render_width=w,
                render_height=h,
                viewport=self.current_viewport,
                tone_map_mode=self.tone_map_mode,
            )
            if raw_rgb is None:
                return
            hud_str = (
                f"🔴 LIVE SIREN-CAST | {tel.get('fps', 0):.1f} FPS | "
                f"Eval: {tel.get('eval_time_ms', 0):.1f}ms | Bitrate: {tel.get('bitrate_kbps', 0):.1f} kbps | GOP #{tel.get('chunk_idx', 0)}"
            )
        elif self.stream_engine is not None:
            res: StreamRenderResult = self.stream_engine.render_at_time(
                t_global=t_sec,
                viewport=self.current_viewport,
                render_width=w,
                render_height=h,
                tone_map_mode=self.tone_map_mode,
                lod_fast=self.is_playing,
            )
            raw_rgb = res.rgb_numpy
            pre_str = " (Prefetched)" if res.is_prefetched else ""
            hud_str = (
                f"⚡ SIREN-ZIP 2.0 [{res.chunk_idx+1:02d}/{res.total_chunks:02d}{pre_str}] | "
                f"{self.last_fps:.1f} FPS | {res.eval_time_ms:.1f}ms"
            )

            if self.telemetry.isVisible():
                sz_mb = os.path.getsize(self.active_file_path) / (1024.0 * 1024.0) if self.active_file_path else 3.4
                self.telemetry.update_telemetry(
                    chunk_idx=res.chunk_idx,
                    total_chunks=res.total_chunks,
                    model_size_mb=sz_mb,
                    master_time_sec=t_sec,
                    local_time_norm=res.t_local,
                    zoom_factor=self.current_zoom,
                    culling_saved_pct=res.culling_saved_pct,
                    paging_ms=res.paging_time_ms,
                    eval_ms=res.eval_time_ms,
                    omega_xy=float(self.meta.get("omega_xy", 30.0)),
                    omega_t=float(self.meta.get("omega_t", 10.0)),
                )
        elif self.single_engine is not None:
            alpha = min(1.0, max(0.0, t_sec / max(0.001, self.total_duration)))
            t_norm = -1.0 + 2.0 * alpha
            res_single: RenderResult = self.single_engine.render_viewport(
                t_val=t_norm,
                viewport=self.current_viewport,
                render_width=w,
                render_height=h,
                lod_fast=self.is_playing,
            )
            raw_rgb = res_single.rgb_numpy
            hud_str = f"⚡ SIREN-ZIP 1.0 | {self.last_fps:.1f} FPS | {res_single.compute_time_ms:.1f}ms"
        elif self.baseline_cap is not None and self.baseline_cap.isOpened():
            frame = self.get_baseline_frame_at_time(t_sec)
            if frame is not None:
                # Apply effects and subtitles at the displayed size. Running
                # them on every 4K source pixel stalls the Qt event loop.
                if frame.shape[1] > w or frame.shape[0] > h:
                    scale = min(w / frame.shape[1], h / frame.shape[0])
                    display_size = (
                        max(1, round(frame.shape[1] * scale)),
                        max(1, round(frame.shape[0] * scale)),
                    )
                    raw_rgb = cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA)
                else:
                    raw_rgb = frame
            else:
                return
            hud_str = f"🎬 Baseline Video | {self.last_fps:.1f} FPS"
        else:
            return

        # 1. Apply Video Equalizer / Color FX
        processed_rgb = self.video_fx.apply(raw_rgb)

        # 2. Render Vector Subtitles if active
        final_rgb = self.subtitle_engine.render_overlay(processed_rgb, current_sec=t_sec)

        # 3. Measure FPS
        self.fps_frame_count += 1
        elapsed = time.perf_counter() - self.fps_start_time
        if elapsed >= 0.5:
            self.last_fps = self.fps_frame_count / elapsed
            self.fps_frame_count = 0
            self.fps_start_time = time.perf_counter()

        self.lbl_hud_stats.setText(hud_str)

        if self.is_split_mode:
            discrete_frame = self.get_baseline_frame_at_time(t_sec)
            self.split_view.update_buffers(
                siren_rgb=final_rgb,
                discrete_full_frame=discrete_frame,
                viewport=self.current_viewport,
            )
        else:
            self.full_canvas.set_frame_buffer(final_rgb)

    def take_high_res_screenshot(self) -> None:
        """Render continuous mathematical coordinate field at full 4K UHD (3840x2160) and save to runs/."""
        if self.media_session:
            image = self.media_session.surfaces[-1].image
            if image is not None:
                os.makedirs("runs", exist_ok=True)
                path = os.path.join("runs", f"screenshot_{int(time.time())}.png")
                if image.save(path):
                    self.osd.show_notification(f"Snapshot saved: {os.path.basename(path)}")
            return
        if self.stream_engine is None and self.single_engine is None and self.baseline_cap is None:
            return

        os.makedirs("runs", exist_ok=True)
        shot_path = os.path.join("runs", f"screenshot_{int(time.time())}.png")
        shot_w, shot_h = 3840, 2160
        self.osd.show_notification("📸 Generating 4K Continuous Shot...")
        QApplication.processEvents()

        if self.stream_engine is not None:
            res = self.stream_engine.render_at_time(
                t_global=self.current_global_time,
                viewport=self.current_viewport,
                render_width=shot_w,
                render_height=shot_h,
                tone_map_mode=self.tone_map_mode,
            )
            raw = res.rgb_numpy
        elif self.single_engine is not None:
            alpha = min(1.0, max(0.0, self.current_global_time / max(0.001, self.total_duration)))
            res = self.single_engine.render_viewport(
                t_val=-1.0 + 2.0 * alpha,
                viewport=self.current_viewport,
                render_width=shot_w,
                render_height=shot_h,
            )
            raw = res.rgb_numpy
        else:
            frame = self.get_baseline_frame_at_time(self.current_global_time)
            raw = cv2.resize(frame, (shot_w, shot_h)) if frame is not None else np.zeros((shot_h, shot_w, 3), dtype=np.uint8)

        processed = self.video_fx.apply(raw)
        bgr = cv2.cvtColor(processed, cv2.COLOR_RGB2BGR)
        cv2.imwrite(shot_path, bgr)
        self.osd.show_notification(f"📸 4K Shot Saved: {os.path.basename(shot_path)}", duration_ms=2500)

    def closeEvent(self, event) -> None:
        self.closing = True
        self.fullscreen_timer.stop()
        self._remove_media_session()
        if self.export_worker is not None:
            self.export_worker.stop_requested.set()
        if self.track_workers or self.export_worker is not None:
            event.ignore()
            QTimer.singleShot(50, self.close)
            return
        self.playback_timer.stop()
        if self.baseline_cap is not None:
            self.baseline_cap.release()
            self.baseline_cap = None
        self.audio_clock.cleanup()
        if self.stream_engine is not None:
            self.stream_engine.close()
        super().closeEvent(event)


def launch_player_app(
    neura_path: Optional[str] = None,
    baseline_path: Optional[str] = None,
    archive_options=(False, "pyav", "auto"),
    autoplay=True,
) -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    window = SirenPlayerWindow(neura_path=neura_path, baseline_path=baseline_path, archive_options=archive_options,
                              autoplay=autoplay)
    window.show()
    window.raise_()
    window.activateWindow()

    # Force Windows OS to bring GUI window to foreground and flash taskbar
    try:
        import ctypes
        import ctypes.wintypes

        hwnd = int(window.winId())
        user32 = ctypes.windll.user32

        # Allow any process to set foreground
        user32.AllowSetForegroundWindow(-1)

        # SW_SHOW (5) — activates the window and displays it in current size/position
        SW_SHOW = 5
        user32.ShowWindow(hwnd, SW_SHOW)

        # Bring above all other windows, then restore normal z-order
        HWND_TOPMOST    = ctypes.wintypes.HWND(-1)
        HWND_NOTOPMOST  = ctypes.wintypes.HWND(-2)
        SWP_NOMOVE      = 0x0002
        SWP_NOSIZE      = 0x0001
        user32.SetWindowPos(hwnd, HWND_TOPMOST,    0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
        user32.SetWindowPos(hwnd, HWND_NOTOPMOST,  0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
        user32.SetForegroundWindow(hwnd)

        # Flash the taskbar button so the user notices if the window is behind something
        class FLASHWINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize",    ctypes.c_uint),
                ("hwnd",      ctypes.wintypes.HWND),
                ("dwFlags",   ctypes.c_uint),
                ("uCount",    ctypes.c_uint),
                ("dwTimeout", ctypes.c_uint),
            ]
        FLASHW_ALL       = 0x00000003
        FLASHW_TIMERNOFG = 0x0000000C
        fi = FLASHWINFO(
            cbSize=ctypes.sizeof(FLASHWINFO),
            hwnd=hwnd,
            dwFlags=FLASHW_ALL | FLASHW_TIMERNOFG,
            uCount=5,
            dwTimeout=0,
        )
        user32.FlashWindowEx(ctypes.byref(fi))

    except Exception:
        pass

    print("🎬 Siren-VLC Media Player is now running. Close window to exit.", flush=True)
    # Asynchronously pre-warm CUDA in background so UI opens in < 200 ms with zero freeze
    threading.Thread(target=_warmup_cuda_background, daemon=True).start()
    app.exec()
