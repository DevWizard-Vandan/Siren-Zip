"""Budget fitting must reject oversize candidates and preserve full accounting."""

from pathlib import Path

from scripts import benchmark_matched_size as benchmark


def test_rate_fitting_corrects_overshoot_and_resumes_verified_result(tmp_path, monkeypatch) -> None:
    calls = []

    def fake_encode(source, folder, geometry, codec, bitrate, threads):
        folder.mkdir()
        duration = geometry["frames"] * geometry["fps_den"] / geometry["fps_num"]
        video = folder / "video.mp4"
        # Model a real encoder overshooting requested bitrate by 20%.
        video.write_bytes(b"v" * int(bitrate * duration / 8 * 1.2))
        calls.append(bitrate)
        return video, {"bitrate_bps": bitrate, "commands": [], "encode_seconds": 0}

    monkeypatch.setattr(benchmark, "encode_attempt", fake_encode)
    geometry = {"width": 960, "height": 540, "frames": 120, "fps_num": 24, "fps_den": 1}
    folder = tmp_path / "control"
    result = benchmark.fit_control(tmp_path / "source", folder, geometry, "h264", b"audio" * 100,
                                   "0" * 64, 20_000, 0.0025, 6, 4)
    assert result["attempts"][0]["total_bytes"] > 20_000
    assert 19_950 <= result["total_bytes"] <= 20_000
    assert Path(result["archive_path"]).stat().st_size == result["total_bytes"]
    assert result["byte_shortfall"] == 20_000 - result["total_bytes"]
    before = len(calls)
    resumed = benchmark.fit_control(tmp_path / "source", folder, geometry, "h264", b"audio" * 100,
                                    "0" * 64, 20_000, 0.0025, 6, 4)
    assert resumed == result
    assert len(calls) == before
