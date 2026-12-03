"""Sparse residual decoder contracts and native crop gain equivalence."""

import struct

import cv2
import numpy as np
import pytest
import zstandard as zstd

from scripts.experiment_sparse_residual import native_gain
from src.hybrid.package import open_archive
from src.hybrid.sparse_residual import RECORD, SparseReader, apply_records, decode_records, encode_records, pack_sparse


def geometry():
    return {"width": 34, "height": 18, "frames": 3, "fps_num": 24, "fps_den": 1}


def test_partial_tile_correction_and_roundtrip(tmp_path):
    records = np.zeros(1, dtype=RECORD)
    records["frame"], records["tile"] = 1, 5
    records["coefficients"][:, :, 0] = 8  # q=4 and DC normalization 1/16 gives +2.
    blob = encode_records(records)
    assert np.array_equal(decode_records(blob, geometry()), records)
    path = tmp_path / "sparse.neura"
    pack_sparse(path, b"video", b"audio", blob, geometry(), "0" * 64, "av1")
    with open_archive(path) as reader:
        assert isinstance(reader, SparseReader)
        base = np.full((18, 34, 3), 128, dtype=np.uint8)
        assert np.array_equal(reader.reconstruct(0, base), base)
        corrected = reader.reconstruct(1, base)
        assert np.all(corrected[16:, 32:] == 130)
        assert np.all(corrected[:16] == 128)
        assert np.all(corrected[:, :32] == 128)
        assert reader.make_model(None) is None


@pytest.mark.parametrize("factor", [1, 4])
def test_gain_crop_matches_full_native_error_including_edges(factor):
    rng = np.random.default_rng(2026)
    base = rng.integers(32, 180, size=(18, 34, 3), dtype=np.uint8)
    native = rng.integers(32, 180, size=(18 * factor, 34 * factor, 3), dtype=np.uint8)
    before = cv2.resize(base, (34 * factor, 18 * factor), interpolation=cv2.INTER_LINEAR)
    for tile in range(6):
        record = np.zeros(1, dtype=RECORD)
        record["tile"] = tile
        record["coefficients"] = rng.integers(-6, 7, size=(1, 3, 4))
        after = cv2.resize(apply_records(base, record), (34 * factor, 18 * factor), interpolation=cv2.INTER_LINEAR)
        full_gain = cv2.norm(native, before, cv2.NORM_L2SQR) - cv2.norm(native, after, cv2.NORM_L2SQR)
        assert native_gain(native, base, tile, record[0]["coefficients"]) == pytest.approx(full_gain, abs=1e-5, rel=0)


def test_reject_duplicate_or_oversized_expanded_records():
    records = np.zeros(2, dtype=RECORD)
    with pytest.raises(ValueError, match="unique and sorted"):
        decode_records(encode_records(records), geometry())
    malformed = struct.pack("<4sI", b"SPR1", 1) + zstd.ZstdCompressor().compress(b"x" * 1_000_000)
    with pytest.raises(ValueError, match="expanded size"):
        decode_records(malformed, geometry())


@pytest.mark.parametrize("audio_format,payload,member", [("aac", b"aac payload", "audio.m4a"), ("none", b"", None)])
def test_aac_and_silent_layouts_preserve_bytes_and_reject_extra_members(tmp_path, audio_format, payload, member):
    import zipfile
    path = tmp_path / f"{audio_format}.neura"
    blob = encode_records(np.empty(0, dtype=RECORD))
    pack_sparse(path, b"video", payload, blob, geometry(), "0" * 64, "av1", audio_format=audio_format)
    with open_archive(path) as reader:
        assert reader.manifest["version"] == 2
        if member is None:
            assert reader.audio_path is None
        else:
            assert reader.audio_path.name == member
            assert reader.audio_path.read_bytes() == payload
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("unexpected_audio.bin", b"extra")
    with pytest.raises(ValueError, match="Unexpected sparse container members"):
        open_archive(path)


def test_versioned_bt709_contract_and_reject_legacy_relabeling(tmp_path):
    import json
    import zipfile
    from src.hybrid.media_capture import BT709_COLOR, BT709_RGB, LEGACY_RGB
    path = tmp_path / "bt709.neura"
    blob = encode_records(np.empty(0, dtype=RECORD))
    pack_sparse(path, b"video", b"", blob, geometry(), "0" * 64, "av1", audio_format="none", rgb_contract=BT709_RGB)
    with open_archive(path) as reader:
        assert reader.manifest["version"] == 3
        assert reader.manifest["color"] == BT709_COLOR
        assert reader.rgb_contract == BT709_RGB
    with zipfile.ZipFile(path) as archive:
        blobs = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(blobs["manifest.json"])
    for name, version, color in [("legacy_relabel", 2, BT709_COLOR), ("wrong_range", 3, {**BT709_COLOR, "range": "full"}),
                                 ("missing_color", 3, None)]:
        altered = {**manifest, "version": version}
        if color is None:
            altered.pop("color")
        else:
            altered["color"] = color
        invalid = tmp_path / f"{name}.neura"
        with zipfile.ZipFile(invalid, "w") as archive:
            for member, payload in blobs.items():
                archive.writestr(member, json.dumps(altered) if member == "manifest.json" else payload)
        with pytest.raises(ValueError, match="color contract"):
            open_archive(invalid)
    legacy = tmp_path / "legacy.neura"
    pack_sparse(legacy, b"video", b"", blob, geometry(), "0" * 64, "av1", audio_format="none")
    with open_archive(legacy) as reader:
        assert reader.rgb_contract == LEGACY_RGB


def test_audit_real_aac_and_silent_native_video_and_catches_dropped_audio(tmp_path):
    import shutil
    import subprocess
    from scripts.experiment_sparse_residual import audit
    from scripts.verify_hybrid_mvp import file_hash
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg is required for this media integration test")
    source, base, audio = (tmp_path / name for name in ("source.mp4", "base.mp4", "audio.m4a"))
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:size=128x72:rate=24",
                    "-f", "lavfi", "-i", "sine=frequency=400:sample_rate=48000", "-t", "0.5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(source)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-map", "0:v:0", "-an", "-c:v", "copy", str(base)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-map", "0:a:0", "-vn", "-c:a", "copy", str(audio)], check=True)
    video = {"width": 128, "height": 72, "frames": 12, "fps_num": 24, "fps_den": 1}
    records = np.zeros(1, dtype=RECORD)
    records["frame"] = 1
    records["coefficients"][:, :, 0] = 8  # deliberately worsen one otherwise identical frame
    archive = tmp_path / "aac.neura"
    pack_sparse(archive, base.read_bytes(), audio.read_bytes(), encode_records(records), video, file_hash(source), "h264", audio_format="aac")
    report = audit(archive, source, per_frame_path=tmp_path / "frames.csv")
    assert report["audio_identical"] is True
    assert report["frames"] == 12
    assert report["regressing_native_frames"] == [1]
    assert report["per_frame_csv_sha256"] == file_hash(tmp_path / "frames.csv")
    silent = tmp_path / "silent.neura"
    pack_sparse(silent, base.read_bytes(), b"", encode_records(np.empty(0, dtype=RECORD)), video, file_hash(source), "h264", audio_format="none")
    with pytest.raises(ValueError, match="drops source audio"):
        audit(silent, source)
    silent_source_archive = tmp_path / "silent_source.neura"
    pack_sparse(silent_source_archive, base.read_bytes(), b"", encode_records(np.empty(0, dtype=RECORD)), video, file_hash(base), "h264", audio_format="none")
    report = audit(silent_source_archive, base)
    assert report["audio_identical"] is None
    assert report["audio_pcm_bytes"] is None
    assert report["regressing_native_frames"] == []
