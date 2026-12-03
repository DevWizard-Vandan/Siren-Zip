"""Full silent playback completion, paused seeks and measurement receipts."""

import json
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse
from src.hybrid.media_capture import BT709_RGB


@pytest.mark.parametrize("video_start", [Fraction(0), Fraction(1, 4)])
def test_full_silent_player_session_and_normal_paused_seek_path(tmp_path, video_start):
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg is required")
    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=24",
                    "-frames:v", "48", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-color_range", "tv",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709", str(source)], check=True)
    archive = tmp_path / "silent.neura"
    geometry = {"width": 128, "height": 72, "frames": 48, "fps_num": 24, "fps_den": 1}
    pack_sparse(archive, source.read_bytes(), b"", encode_records(np.empty(0, dtype=RECORD)), geometry,
                file_hash(source), "h264", audio_format="none", rgb_contract=BT709_RGB,
                video_start=video_start)
    output = tmp_path / "session.json"
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts/measure_player_session.py"), str(archive),
                    "--device", "cpu", "--output", str(output)], cwd=root, check=True,
                   capture_output=True, text=True, timeout=60)
    result = json.loads(output.read_text())
    assert result["complete"] and result["worker_stopped"]
    assert result["source_frames"] == 48
    assert result["last_submitted_frame"] == 47
    assert result["first_submitted_frame"] == 0
    assert result["video_start_seconds"] == float(video_start)
    assert result["events"][0]["frame_timestamp_ms"] == float(video_start) * 1000
    if video_start:
        assert result["first_frame_delay_from_clock_ms"] >= float(video_start) * 1000
    assert result["unique_submitted_frames"] + result["unsubmitted_frames"] == 48
    assert 0 < result["unique_widget_paint_frames"] <= result["unique_submitted_frames"]
    assert [seek["frame"] for seek in result["seeks"]] == [0, 47, 0]
    assert result["script_entry_to_first_submission_ms"] > 0
    assert result["sampled_peak_rss_bytes"] > 0
    assert result["audio_position_minus_frame_pts_ms_p95"] is None


def test_audio_clock_interpolates_sparse_updates_and_holds_when_stalled():
    from types import SimpleNamespace
    from scripts.play_hybrid_mvp import HybridWindow
    state = SimpleNamespace(reader=SimpleNamespace(audio_path="audio"),
                            audio=SimpleNamespace(position=lambda: 1000), playing=True,
                            audio_clock_position=None, audio_clock_at=0, started_at=5.)
    assert HybridWindow._media_seconds(state, 10.) == 1.
    assert HybridWindow._media_seconds(state, 10.05) == pytest.approx(1.05)
    assert HybridWindow._media_seconds(state, 11.) == pytest.approx(1.1)
    state.audio.position = lambda: 1100
    assert HybridWindow._media_seconds(state, 11.02) == pytest.approx(1.1)
    state.playing = False
    assert HybridWindow._media_seconds(state, 11.08) == pytest.approx(1.1)
    state.reader.audio_path = None
    assert HybridWindow._media_seconds(state, 11.08) == pytest.approx(6.08)


def test_paused_seek_keeps_target_fixed_while_decode_is_pending():
    import queue
    from types import SimpleNamespace
    from PySide6.QtMultimedia import QMediaPlayer
    from scripts.play_hybrid_mvp import HybridWindow
    requested = []
    state = SimpleNamespace(playing=False, paused_at=50., started_at=45., fps=60.,
                            video={"frames": 601}, reader=SimpleNamespace(audio_path=None),
                            audio=SimpleNamespace(error=lambda: QMediaPlayer.NoError),
                            decoder=SimpleNamespace(error=None, frames=queue.Queue(), advance_to=requested.append),
                            pending=None, current_index=0, presented_at=0.)
    HybridWindow._tick(state)
    assert requested == [300]
