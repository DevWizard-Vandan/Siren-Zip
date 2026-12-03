"""Stored filter math, byte accounting and reader compatibility contracts."""

import hashlib
import json
import zipfile

import numpy as np
import pytest

from src.hybrid.fitted_filter import apply_filter, decode_filter, encode_filter, fit_filter
from src.hybrid.media_capture import BT709_RGB
from src.hybrid.package import open_archive
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse


def identity():
    coefficients = np.zeros((3, 10), dtype=np.int16)
    coefficients[:, 4] = 4096
    return coefficients


def test_filter_matches_independent_integer_reference_at_borders_and_rounding():
    rng = np.random.default_rng(12)
    rgb = rng.integers(0, 256, size=(7, 9, 3), dtype=np.uint8)
    coefficients = rng.integers(-500, 500, size=(3, 10), dtype=np.int16)
    coefficients[:, 4] += 4096
    expected = np.empty_like(rgb)
    for y in range(rgb.shape[0]):
        for x in range(rgb.shape[1]):
            for channel in range(3):
                value = int(coefficients[channel, 9]) * 16
                for ky in range(3):
                    for kx in range(3):
                        value += int(rgb[min(max(y + ky - 1, 0), 6), min(max(x + kx - 1, 0), 8), channel]) * int(coefficients[channel, ky * 3 + kx])
                expected[y, x, channel] = min(max((value + 2048) // 4096, 0), 255)
    assert np.array_equal(apply_filter(rgb, decode_filter(encode_filter(coefficients))), expected)
    assert np.array_equal(apply_filter(rgb, identity()), rgb)
    half = identity()
    half[:, 9] = 128
    assert np.all(apply_filter(np.full((1, 1, 3), 100, np.uint8), half) == 101)
    with pytest.raises(ValueError, match="header or length"):
        decode_filter(encode_filter(coefficients)[:-1])


def test_regression_fit_recovers_predictable_offset_and_spatial_residual():
    rng = np.random.default_rng(2026)
    features = rng.normal(0, 20, size=(20000, 10))
    features[:, 9] = 1
    weights = np.array([.1, -.05, 0, .03, .01, 0, -.02, .05, .01, 1.25])
    gram = np.repeat((features.T @ features)[None], 3, axis=0)
    cross = np.repeat((features.T @ (features @ weights))[None], 3, axis=0)
    result = fit_filter(gram, cross, len(features))
    expected = np.insert(weights[:8], 4, 1 + weights[8] - sum(weights[:8]))
    assert np.allclose(result[:, :9] / 4096, expected, atol=.0003)
    assert np.allclose(result[:, 9] / 256, 1.25, atol=.004)


def test_version_four_reader_gate_integrity_and_legacy_preservation(tmp_path):
    geometry = {"width": 9, "height": 7, "frames": 3, "fps_num": 24, "fps_den": 1}
    blob = encode_records(np.empty(0, dtype=RECORD))
    coefficients = identity()
    coefficients[:, 9] = 512
    path = tmp_path / "filtered.neura"
    size = pack_sparse(path, b"video", b"audio", blob, geometry, "0" * 64, "av1", audio_format="aac",
                       rgb_contract=BT709_RGB, fitted_filter=encode_filter(coefficients), filter_gate=b"\x02")
    assert size == path.stat().st_size
    rgb = np.full((7, 9, 3), 100, dtype=np.uint8)
    with open_archive(path) as reader:
        assert reader.manifest["version"] == 4
        assert not reader.enhance_at(0) and reader.enhance_at(1)
        assert np.array_equal(reader.reconstruct(0, rgb), rgb)
        assert np.all(reader.reconstruct(1, rgb) == 102)
        assert reader.audio_path.read_bytes() == b"audio"
        with pytest.raises(IndexError):
            reader.reconstruct(3, rgb)
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(members["manifest.json"])
    malformed = b"FIR1"
    manifest["members"]["filter.bin"] = {"bytes": len(malformed), "sha256": hashlib.sha256(malformed).hexdigest()}
    members["manifest.json"] = json.dumps(manifest).encode()
    members["filter.bin"] = malformed
    corrupt = tmp_path / "invalid.neura"
    with zipfile.ZipFile(corrupt, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="header or length"):
        open_archive(corrupt)
    with pytest.raises(ValueError, match="one gate bit"):
        pack_sparse(tmp_path / "short_gate.neura", b"video", b"audio", blob, geometry, "0" * 64, "av1",
                    rgb_contract=BT709_RGB, fitted_filter=encode_filter(coefficients), filter_gate=b"")
    legacy = tmp_path / "legacy.neura"
    pack_sparse(legacy, b"video", b"audio", blob, geometry, "0" * 64, "av1", audio_format="aac", rgb_contract=BT709_RGB)
    with open_archive(legacy) as reader:
        assert reader.manifest["version"] == 3
        assert reader.filter_coefficients is None
        assert np.array_equal(reader.reconstruct(1, rgb), rgb)


def test_metric_reproduction_allows_throughput_change_but_rejects_quality_change(tmp_path):
    from scripts.experiment_fitted_filter import verify_metric_reproduction
    from scripts.verify_hybrid_mvp import file_hash
    baseline = tmp_path / "old" / "base.neura"
    old_log = baseline.parent / "perceptual/vmaf_frames.json"
    new_log = tmp_path / "new/baseline_perceptual/vmaf_frames.json"
    old_log.parent.mkdir(parents=True)
    new_log.parent.mkdir(parents=True)
    quality = {"version": "test", "fps": 10, "frames": [{"frameNum": 0, "metrics": {"vmaf": 80}}]}
    old_log.write_text(json.dumps(quality))
    new_log.write_text(json.dumps({**quality, "fps": 20}))
    recorded = {"frame_log_sha256": file_hash(old_log), "reconstructed_rgb_sha256": "same", "config": {"model": "same"}}
    measured = {"reconstructed_rgb_sha256": "same", "config": {"model": "same"}}
    verify_metric_reproduction(baseline, tmp_path / "new", recorded, measured)
    quality["frames"][0]["metrics"]["vmaf"] = 81
    new_log.write_text(json.dumps(quality))
    with pytest.raises(ValueError, match="per-frame metrics differ"):
        verify_metric_reproduction(baseline, tmp_path / "new", recorded, measured)
