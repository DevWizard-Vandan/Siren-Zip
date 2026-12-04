"""Regression for the native export → compare → seek → report workflow."""

import json
import os
import shutil
import subprocess
from threading import Event
import time

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from src.hybrid.archive_export import Cancelled, export_archive
from src.hybrid.package import open_archive
from src.ui.main_window import SirenPlayerWindow


def wait_for(app, check, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if check():
            return
        time.sleep(.003)
    pytest.fail("Timed out waiting for SIREN-VLC.")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="Needs the FFmpeg export backend")
def test_native_archive_export_comparison_and_report(tmp_path):
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if "libaom-av1" not in encoders or "libx264" not in encoders:
        pytest.skip("Needs FFmpeg built with libaom AV1 and H.264 encoding")
    source = tmp_path / "original.mp4"
    archive = tmp_path / "export.neura"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24",
                    "-t", "2.5", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)

    cancelled = Event()

    def stop_encode(value, stage):
        if stage.startswith("Encoding video"):
            cancelled.set()

    with pytest.raises(Cancelled):
        export_archive(source, archive, 37, 8, cancelled, stop_encode)
    assert not archive.exists()
    assert not list(tmp_path.glob(".siren-export-*"))
    export_archive(source, archive, 37, 8, Event(), lambda amount, stage: None)

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = SirenPlayerWindow()
    window.show()
    try:
        window.open_comparison(str(source), str(archive), autoplay=True)
        session = window.media_session
        wait_for(app, lambda: session.position > 1.3 or session.last_error)
        assert not session.last_error
        telemetry = session.dashboard.current
        assert telemetry["original"]["painted_frames"] > 0
        assert abs(telemetry["video_drift_ms"]) <= 6
        assert session.dashboard.metadata["archive"]["bytes"] == archive.stat().st_size

        window.toggle_play_pause()
        session.seek(1.85)
        wait_for(app, lambda: all(session.painted) or session.last_error)
        assert not session.last_error
        assert abs(session.painted[0].pts - 1.85) < .06
        assert abs(session.painted[0].pts - session.painted[1].pts) <= .006
        generation = session.generation
        QTest.mouseDClick(session.surfaces[0], Qt.MouseButton.LeftButton)
        assert window.isFullScreen()
        assert not session.dashboard.isVisible()
        assert window.top_chrome.isHidden() and window.bottom_chrome.isHidden()
        QTest.keyClick(window, Qt.Key.Key_2)
        assert session.panels[1].isHidden()
        QTest.keyClick(window, Qt.Key.Key_3)
        assert session.panels[0].isHidden()
        surface = session.surfaces[1]
        central = window.centralWidget()
        wait_for(app, lambda: surface.size() == central.size())
        assert window.geometry() == window.screen().geometry()
        fullscreen_size = surface.size()
        assert all(not header.isVisible() for header in session.pane_headers)

        QCursor.setPos(central.mapToGlobal(QPoint(central.width() // 2, 2)))
        wait_for(app, window.top_chrome.isVisible)
        assert window.main_menu.isVisible() and window.workspace_header.isVisible()
        assert session.pane_headers[1].isVisible() and not session.pane_headers[0].isVisible()
        assert window.bottom_chrome.isHidden() and surface.size() == fullscreen_size

        QCursor.setPos(central.mapToGlobal(QPoint(central.width() // 2, central.height() - 3)))
        wait_for(app, lambda: window.bottom_chrome.isVisible() and window.top_chrome.isHidden())
        assert window.bottom_bar.isVisible() and surface.size() == fullscreen_size
        QCursor.setPos(central.mapToGlobal(central.rect().center()))
        wait_for(app, window.bottom_chrome.isHidden)

        QTest.keyClick(window, Qt.Key.Key_1)
        assert all(panel.isVisible() for panel in session.panels)
        assert window.media_session is session and session.generation == generation
        QTest.keyClick(window, Qt.Key.Key_Escape)
        assert not window.isFullScreen()
        assert window.main_menu.isVisible() and window.bottom_bar.isVisible()
        assert all(header.isVisible() for header in session.pane_headers)
        output = tmp_path / "report.json"
        session.dashboard.write_report(output)
        assert json.loads(output.read_text(encoding="utf-8"))["samples"][0]["timestamp_utc"]

        different_source = tmp_path / "different.mp4"
        different_source.write_bytes(source.read_bytes() + b"extra bytes")
        window.open_comparison(str(different_source), str(archive))
        wrong_pair = window.media_session
        wait_for(app, lambda: wrong_pair.last_error)
        assert "exact original" in wrong_pair.last_error
    finally:
        window.close()
        wait_for(app, lambda: not window.track_workers)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="Needs the FFmpeg export backend")
def test_mkv_opus_export_preserves_trimmed_audio(tmp_path):
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if any(codec not in encoders for codec in ("libaom-av1", "libx264", "libopus")):
        pytest.skip("Needs FFmpeg with libaom AV1, H.264 and Opus encoding")
    source = tmp_path / "source.mkv"
    archive = tmp_path / "output.neura"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30000/1001",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "libopus", str(source)], check=True)
    export_archive(source, archive, 37, 8, Event(), lambda amount, stage: None)
    with open_archive(archive) as reader:
        assert reader.manifest["video"]["frames"] == 30
        assert reader.manifest["audio_codec"] in {"opus-ogg-copy", "opus-matroska-copy"}
        hashes = [subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
                                           "-c:a", "pcm_f32le", "-f", "hash", "-hash", "sha256", "-"])
                  for path in (source, reader.audio_path)]
        assert hashes[0] == hashes[1]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="Needs FFmpeg to generate an Opus MKV fixture")
def test_media_session_audio_playback_does_not_reseek_on_startup_buffer(tmp_path):
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if any(codec not in encoders for codec in ("libx264", "libopus")):
        pytest.skip("Needs FFmpeg with H.264 and Opus encoding")
    source = tmp_path / "audio_clip.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "2.0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "libopus", str(source)], check=True)

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = SirenPlayerWindow()
    window.show()
    try:
        window.load_media_file(str(source))
        session = window.media_session
        wait_for(app, lambda: (session.ready and not session.preview) or session.last_error)
        assert not session.last_error

        seeks = []
        player = session.players[0]
        orig_set_position = player.setPosition
        player.setPosition = lambda ms: (seeks.append(ms), orig_set_position(ms))[1]

        window.toggle_play_pause()
        deadline = time.monotonic() + 1.4
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

        assert session.playing
        assert seeks == []
    finally:
        window.close()
        wait_for(app, lambda: not window.track_workers)
