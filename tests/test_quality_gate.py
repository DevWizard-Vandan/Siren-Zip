import json
import shutil
import subprocess

import numpy as np
import pytest
from scripts.audit_archive import run, source_facts
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.media_capture import BT709_COLOR
from src.hybrid.quality_gate import QualityPolicy, evaluate_quality
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse


def evidence():
    video = {"width": 1920, "height": 1080, "frames": 12, "fps_num": 24, "fps_den": 1}
    source = {"bytes": 10000, "sha256": "a" * 64, "video": video, "audio_tracks": 1,
              "archive_audio_codec": "aac-m4a-copy", "timing_supported": True, "track_layout_supported": True,
              "timeline": {"video_start_num": 0, "video_start_den": 1}}
    manifest = {"source_sha256": source["sha256"], "video": video.copy(), "color": BT709_COLOR.copy(),
                "audio_codec": "aac-m4a-copy"}
    audit = {"frames": 12, "native_dimensions": {"width": 1920, "height": 1080}, "audio_identical": True,
             "archive_audio_start": "0",
             "quality": {"corrected_native": {"global_rgb_psnr_db": 43}}}
    perceptual = {"config": {"source_sha256": source["sha256"], "archive_sha256": "b" * 64,
                            "geometry": video.copy(), "native": [1920, 1080], "frames": 12,
                            "rgb_contract": BT709_COLOR["rgb_contract"]},
                  "vmaf_mean": 97, "vmaf_p5": 94, "reconstructed_rgb_sha256": "c" * 64}
    return {"source": source, "manifest": manifest, "archive_bytes": 3000, "archive_sha256": "b" * 64,
            "audit": audit, "perceptual": perceptual, "source_free_rgb_sha256": "c" * 64}


def test_exact_ceiling_passes_only_a_numeric_screen():
    result = evaluate_quality(**evidence())
    assert result["meets_numeric_screen"] and result["complete_byte_ceiling"] == 3000
    assert "not established" in result["subjective_transparency"]


@pytest.mark.parametrize("path,value,failed", [
    (("archive_bytes",), 3001, "complete_storage_budget"),
    (("source", "bytes"), True, "complete_storage_budget"),
    (("manifest", "source_sha256"), "d" * 64, "source_identity"),
    (("perceptual", "config", "archive_sha256"), "d" * 64, "archive_identity"),
    (("manifest", "video", "width"), 960, "native_geometry_and_rate"),
    (("audit", "frames"), 11, "every_frame_audited"),
    (("perceptual", "config", "frames"), 11, "every_frame_audited"),
    (("manifest", "color", "rgb_contract"), "legacy", "explicit_bt709_contract"),
    (("audit", "audio_identical"), False, "all_audio_preserved"),
    (("source", "audio_tracks"), 2, "all_audio_preserved"),
    (("source", "track_layout_supported"), False, "supported_track_layout"),
    (("source", "timing_supported"), False, "supported_original_timing"),
    (("source", "timeline"), {"video_start_num": 41, "video_start_den": 1000}, "supported_original_timing"),
    (("audit", "archive_audio_start"), "1/20", "supported_original_timing"),
    (("source_free_rgb_sha256",), None, "independent_source_free_decode"),
    (("audit", "quality", "corrected_native", "global_rgb_psnr_db"), float("nan"), "pooled_rgb_psnr"),
    (("perceptual", "vmaf_mean"), float("inf"), "mean_vmaf"),
    (("perceptual", "vmaf_mean"), 101, "mean_vmaf"),
    (("perceptual", "vmaf_mean"), 94.9, "mean_vmaf"),
    (("perceptual", "vmaf_p5"), 89.9, "fifth_percentile_vmaf"),
    (("perceptual", "vmaf_p5"), True, "fifth_percentile_vmaf"),
])
def test_incomplete_wrong_or_nonfinite_evidence_never_passes(path, value, failed):
    data = evidence()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    result = evaluate_quality(**data)
    assert not result["meets_numeric_screen"] and failed in result["failed_checks"]


def test_silence_cannot_hide_dropped_audio():
    data = evidence()
    data["manifest"]["audio_codec"] = "none"
    data["audit"]["audio_identical"] = None
    assert "all_audio_preserved" in evaluate_quality(**data)["failed_checks"]
    data["source"]["audio_tracks"] = 0
    assert evaluate_quality(**data)["meets_numeric_screen"]


@pytest.mark.parametrize("options", [
    {"max_source_ratio": 0}, {"max_source_ratio": 1.01}, {"min_mean_vmaf": float("nan")},
    {"min_mean_vmaf": 101}, {"min_mean_vmaf": True}, {"min_p5_vmaf": 99}, {"min_rgb_psnr_db": -1},
])
def test_invalid_policy_is_rejected(options):
    with pytest.raises(ValueError):
        QualityPolicy(**options)


def test_real_decoder_audit_rejects_overhead_without_touching_source(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg required")
    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24",
                    "-frames:v", "8", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-color_range", "tv",
                    "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709", str(source)], check=True)
    original = file_hash(source)
    facts = source_facts(source)
    archive = tmp_path / "reference.neura"
    pack_sparse(archive, source.read_bytes(), b"", encode_records(np.empty(0, dtype=RECORD)),
                facts["video"], original, "h264", audio_format="none", rgb_contract=BT709_COLOR["rgb_contract"])
    result = run(source, archive, tmp_path / "audit", QualityPolicy(1, 0, 0, 0))
    assert result["complete"] and result["audit"]["frames"] == 8
    assert result["decision"]["failed_checks"] == ["complete_storage_budget"]
    assert result["source_modified"] is False and file_hash(source) == original
    assert json.loads((tmp_path / "audit/report.json").read_text())["decision"] == result["decision"]
    from scripts.measure_portable_decode import measure as portable_measure
    measured = portable_measure(archive, 1, result["independent_rgb_sha256"])
    assert measured["expected_hash_matched"] and measured["runs"][0]["timed_frames"] == 3
    with pytest.raises(ValueError, match="differs from the audited"):
        portable_measure(archive, 1, "0" * 64)
    with pytest.raises(ValueError, match="different source/archive/policy"):
        run(source, archive, tmp_path / "audit", QualityPolicy(.3, 0, 0, 0))


def test_encoder_refuses_unrepresented_timing_before_any_output(tmp_path, monkeypatch):
    from scripts import encode_archive
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source must survive")
    monkeypatch.setattr(encode_archive, "source_facts", lambda path: {
        "track_layout_supported": True, "timing_supported": False})
    with pytest.raises(ValueError, match="start times"):
        encode_archive.run(source, tmp_path / "output", QualityPolicy())
    assert source.read_bytes() == b"source must survive" and not (tmp_path / "output").exists()


def test_encoder_refuses_input_inside_output_folder(tmp_path):
    from scripts import encode_archive
    source = tmp_path / "source.mp4"
    source.write_bytes(b"keep")
    with pytest.raises(ValueError, match="outside the output"):
        encode_archive.run(source, tmp_path, QualityPolicy())
    assert source.read_bytes() == b"keep"
