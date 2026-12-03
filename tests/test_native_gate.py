"""Native gate must preserve media/model bytes and select by native error."""

import csv
import json

import pytest

from scripts.retarget_hybrid_gate import retarget
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.enhancer import ResidualEnhancer, serialize_model
from src.hybrid.package import HybridReader, write_package


def test_native_gate_preserves_payloads_and_rejects_changed_measurements(tmp_path):
    original = tmp_path / "original.neura"
    model = serialize_model(ResidualEnhancer())
    write_package(original, b"video", b"audio", model, b"\x07", width=16, height=12,
                  frames=3, fps_num=24, fps_den=1, source_sha256="0" * 64)
    table = tmp_path / "per_frame.csv"
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["frame", "gate", "hybrid_base_ablation_native_sse", "hybrid_always_native_sse"])
        writer.writeheader()
        for index, improved in enumerate((5, 20, 5)):
            writer.writerow({"frame": index, "gate": 1, "hybrid_base_ablation_native_sse": 10,
                             "hybrid_always_native_sse": improved})
    (tmp_path / "report.json").write_text(json.dumps({"config": {"hybrid_sha256": file_hash(original)},
        "per_frame_csv_sha256": file_hash(table), "native_dimensions": {"width": 16, "height": 12},
        "source_bytes": 10_000}), encoding="utf-8")
    output = tmp_path / "native.neura"
    result = retarget(original, tmp_path, output)
    assert result["changed_decisions"] == 1
    assert result["predicted_global_native_rgb_psnr_db"] > result["original_global_native_rgb_psnr_db"]
    with HybridReader(original) as before, HybridReader(output) as after:
        assert after.gate == b"\x05"
        for name in ("base.mp4", "audio.opus", "enhancer.npz"):
            assert before.archive.read(name) == after.archive.read(name)
    table.write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="measurements differ"):
        retarget(original, tmp_path, tmp_path / "modified.neura")
