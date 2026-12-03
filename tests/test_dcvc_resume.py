"""Recovery must retain verified complete points and preserve partial files."""
import json
from pathlib import Path
import pytest
from scripts.run_dcvc_baseline import file_hash, preserve_incomplete_points


def make_points(tmp_path):
    streams = tmp_path / "streams/SirenDevelopment"
    streams.mkdir(parents=True)
    source = {"raw_path": str(tmp_path / "sample.yuv"), "source": str(tmp_path / "sample.mp4"),
              "native_width": 4, "native_height": 2, "frames": 2}
    complete = streams / "sample.yuv_q0.bin"
    complete.write_bytes(b"complete stream")
    complete.with_suffix(".json").write_text(json.dumps({"i_frame_num": 1, "p_frame_num": 1}))
    decoded = streams / "sample_30kbps.yuv_q0_30kbps.yuv"
    decoded.write_bytes(b"y" * 24)
    partial = streams / "sample.yuv_q21.bin"
    partial.write_bytes(b"partial stream")
    partial_raw = streams / "sample_20kbps.yuv_q21_20kbps.yuv"
    partial_raw.write_bytes(b"y" * 12)
    return source, complete, decoded, partial, partial_raw


def test_resume_retains_complete_point_and_preserves_partial_outputs(tmp_path):
    source, complete, decoded, partial, partial_raw = make_points(tmp_path)
    before = file_hash(complete), file_hash(decoded)
    receipt = preserve_incomplete_points(tmp_path, {"results": [source]}, {"qps": [0, 21]}, "2026-10-11")
    assert (file_hash(complete), file_hash(decoded)) == before
    assert len(receipt["completed_points_verified"]) == 1
    assert len(receipt["incomplete_outputs_preserved"]) == 2
    assert not partial.exists() and not partial_raw.exists()
    for moved in receipt["incomplete_outputs_preserved"]:
        assert file_hash(Path(moved["preserved"])) == moved["sha256"]


def test_resume_rejects_inconsistent_complete_marker_without_overwriting(tmp_path):
    source, complete, decoded, partial, _ = make_points(tmp_path)
    decoded.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="completed neural point is inconsistent"):
        preserve_incomplete_points(tmp_path, {"results": [source]}, {"qps": [0, 21]}, "2026-10-11")
    assert complete.read_bytes() == b"complete stream" and partial.exists()


def test_resume_rejects_changed_previously_audited_stream(tmp_path):
    source, complete, decoded, partial, _ = make_points(tmp_path)
    audit = tmp_path / "audit/sample/qp00"
    audit.mkdir(parents=True)
    (audit / "report.json").write_text(json.dumps({"config": {"stream_sha256": "0" * 64,
                                                              "decoded_yuv_sha256": file_hash(decoded)}}))
    with pytest.raises(ValueError, match="previously audited completed neural point changed"):
        preserve_incomplete_points(tmp_path, {"results": [source]}, {"qps": [0, 21]}, "2026-10-11")
    assert complete.exists() and partial.exists()
