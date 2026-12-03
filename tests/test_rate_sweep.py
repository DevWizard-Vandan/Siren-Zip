"""New native rate encodes must retain tags and isolate legacy fit caches."""
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess

import pytest
from scripts import benchmark_matched_size as benchmark
from src.hybrid.media_capture import BT709_RGB, PyAVCapture


@pytest.mark.parametrize("codec", ["av1", "hevc"])
def test_real_two_pass_encoder_retains_bt709_samples_and_timing(tmp_path, codec):
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg required")
    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30000/1001",
                    "-frames:v", "8", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-color_range", "tv",
                    "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709", str(source)], check=True)
    video = {"width": 128, "height": 72, "frames": 8, "fps_num": 30000, "fps_den": 1001}
    try:
        output, metadata = benchmark.encode_attempt(source, tmp_path / codec, video, codec, 200_000, 2, color_contract=BT709_RGB)
    except subprocess.CalledProcessError:
        pytest.fail((tmp_path / codec / "encoder.log").read_text()[-5000:])
    capture = PyAVCapture(output, 8, Fraction(30000, 1001), rgb_contract=BT709_RGB)
    try:
        for _ in range(8):
            ok, frame = capture.read()
            assert ok and frame.shape == (72, 128, 3)
        assert capture.read() == (False, None)
    finally:
        capture.release()
    assert len(metadata["commands"]) == 2


def test_fit_cache_cannot_be_reused_under_another_color_contract(tmp_path, monkeypatch):
    def encode(source, folder, geometry, codec, bitrate, threads, color_contract=None):
        folder.mkdir()
        output = folder / "video.mp4"
        output.write_bytes(b"v" * int(bitrate * 5 / 8))
        return output, {"bitrate_bps": bitrate, "video_bytes": output.stat().st_size,
                        "commands": [], "encode_seconds": 0}
    monkeypatch.setattr(benchmark, "encode_attempt", encode)
    geometry = {"width": 128, "height": 72, "frames": 120, "fps_num": 24, "fps_den": 1}
    folder = tmp_path / "control"
    options = dict(audio_format="aac", color_contract=BT709_RGB)
    saved = benchmark.fit_control(tmp_path / "source", folder, geometry, "av1", b"audio" * 100,
                                  "0" * 64, 20_000, .01, 8, 4, **options)
    assert saved["color_contract"] == BT709_RGB
    with pytest.raises(ValueError, match="different color contract"):
        benchmark.fit_control(tmp_path / "source", folder, geometry, "av1", b"audio" * 100,
                              "0" * 64, 20_000, .01, 8, 4, audio_format="aac")
