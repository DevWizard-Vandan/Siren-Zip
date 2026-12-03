"""The experimental hybrid profile must be self-contained and reject corruption."""

from __future__ import annotations

import zipfile
import io
import json

import numpy as np
import pytest
import torch

from src.hybrid.enhancer import ResidualEnhancer, enhance_frame, load_model, serialize_model
from src.hybrid.package import HybridReader, write_package


def test_model_roundtrip_starts_as_identity() -> None:
    model = ResidualEnhancer().eval()
    rgb = np.full((12, 16, 3), 128, dtype=np.uint8)
    decoded = load_model(serialize_model(model), torch.device("cpu"))
    assert np.array_equal(enhance_frame(decoded, rgb, torch.device("cpu")), rgb)


@pytest.mark.parametrize("changed_member", ["gate.bin", "base.mp4", "audio.opus"])
def test_package_verifies_contents_and_gate(tmp_path, changed_member) -> None:
    path = tmp_path / "sample.neura"
    model = serialize_model(ResidualEnhancer())
    write_package(
        path, b"example base", b"example audio", model, b"\x05",
        width=16, height=12, fps_num=24, fps_den=1, frames=3,
        source_sha256="0" * 64,
    )
    with HybridReader(path) as reader:
        assert reader.enhance_at(0)
        assert not reader.enhance_at(1)
        assert reader.enhance_at(2)
        assert reader.make_model(torch.device("cpu")).output.weight.shape[0] == 3

    altered = tmp_path / "altered.neura"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(altered, "w") as target:
        for name in source.namelist():
            payload = source.read(name)
            if name == changed_member:
                payload = bytes([payload[0] ^ 1]) + payload[1:]
            target.writestr(name, payload)
    with pytest.raises(ValueError, match=f"Corrupt {changed_member}"):
        HybridReader(altered)


def test_model_rejects_nonfinite_weights() -> None:
    model = ResidualEnhancer()
    with torch.no_grad():
        model.output.bias[0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        load_model(serialize_model(model), torch.device("cpu"))


def test_model_rejects_oversized_tensor_before_loading() -> None:
    blob = serialize_model(ResidualEnhancer())
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(blob)) as source, zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for entry in source.infolist():
            target.writestr(entry.filename, b"0" * 1_000_000 if entry.filename == "output.bias.npy" else source.read(entry.filename))
    with pytest.raises(ValueError, match="size limit"):
        load_model(out.getvalue(), torch.device("cpu"))


def test_package_rejects_invalid_timing(tmp_path) -> None:
    path = tmp_path / "sample.neura"
    write_package(path, b"base", b"audio", serialize_model(ResidualEnhancer()), b"\x01",
                  width=16, height=12, fps_num=24, fps_den=1, frames=1, source_sha256="0" * 64)
    invalid = tmp_path / "invalid.neura"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(invalid, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name == "manifest.json":
                manifest = json.loads(data)
                manifest["video"]["fps_den"] = 0
                data = json.dumps(manifest).encode()
            target.writestr(name, data)
    with pytest.raises(ValueError, match="frame rate"):
        HybridReader(invalid)
