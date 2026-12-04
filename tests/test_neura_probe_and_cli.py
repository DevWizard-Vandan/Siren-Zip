"""Unit tests for unified .neura probing, comparison manifests, and the CLI."""

from __future__ import annotations

import json
import zipfile

import pytest

from src.cli import main as cli_main
from src.container.neura_v2_format import serialize_v2_header
from src.player.neura_probe import NeuraKind, inspect_neura
from src.ui.comparison_library import BUILTIN_COMPARISONS, load_comparisons
from src.utils.neura_format import serialize_header


def test_inspect_neura_sparse_and_hybrid_zip(tmp_path):
    sparse_path = tmp_path / "sparse.neura"
    with zipfile.ZipFile(sparse_path, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "profile": "siren-sparse-residual-v1",
                    "version": 6,
                    "video": {"width": 128, "height": 72, "frames": 24, "fps_num": 24, "fps_den": 1},
                }
            ),
        )
    desc = inspect_neura(sparse_path)
    assert desc.kind == NeuraKind.SPARSE_RESIDUAL
    assert desc.is_experimental_zip is True
    assert desc.is_sparse_residual is True
    assert desc.is_hybrid_mvp is False
    assert desc.version == 6

    hybrid_path = tmp_path / "hybrid.neura"
    with zipfile.ZipFile(hybrid_path, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"profile": "siren-hybrid-mvp-v1", "version": 1}))
    h_desc = inspect_neura(hybrid_path)
    assert h_desc.kind == NeuraKind.HYBRID_MVP
    assert h_desc.is_hybrid_mvp is True
    assert h_desc.is_experimental_zip is True


def test_inspect_neura_binary_v1_and_v2(tmp_path):
    v2_path = tmp_path / "legacy_v2.neura"
    header = serialize_v2_header(
        total_chunks=2,
        total_duration=4.0,
        base_fps=24.0,
        native_width=1920,
        native_height=1080,
        chunk_duration=2.0,
        hidden_layers=3,
        hidden_features=128,
        omega_xy=30.0,
        omega_t=10.0,
        omega_0_hidden=30.0,
        final_activation="sigmoid",
        num_tensors_per_chunk=8,
        index_table_offset=128,
        index_table_size=80,
    )
    v2_path.write_bytes(header)
    desc_v2 = inspect_neura(v2_path)
    assert desc_v2.kind == NeuraKind.NEURAL_V2
    assert desc_v2.is_experimental_zip is False
    assert desc_v2.version == 2
    assert desc_v2.manifest["width"] == 1920

    v1_path = tmp_path / "legacy_v1.neura"
    v1_header = serialize_header(
        width=640,
        height=360,
        frame_count=24,
        fps=24.0,
        hidden_layers=3,
        hidden_features=64,
        omega_xy=30.0,
        omega_t=10.0,
        omega_0_hidden=30.0,
        final_activation="sigmoid",
        num_tensors=8,
        payload_size=0,
    )
    v1_path.write_bytes(v1_header)
    desc_v1 = inspect_neura(v1_path)
    assert desc_v1.kind == NeuraKind.NEURAL_V1
    assert desc_v1.is_experimental_zip is False
    assert desc_v1.version == 1


def test_inspect_neura_rejects_invalid_archives(tmp_path):
    bad_zip = tmp_path / "no_manifest.neura"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("other.txt", "hello")
    with pytest.raises(ValueError, match="missing manifest.json"):
        inspect_neura(bad_zip)

    bad_magic = tmp_path / "garbage.neura"
    bad_magic.write_bytes(b"NOPE1234")
    with pytest.raises(ValueError, match="Unknown .neura magic bytes"):
        inspect_neura(bad_magic)


def test_load_comparisons_from_manifest(tmp_path, monkeypatch):
    orig = tmp_path / "orig.mkv"
    arch = tmp_path / "arch.neura"
    orig.write_bytes(b"x")
    arch.write_bytes(b"y")
    manifest = tmp_path / "comparisons.json"
    manifest.write_text(
        json.dumps([{"title": "Custom Clip", "original": "orig.mkv", "archive": "arch.neura"}]),
        encoding="utf-8",
    )
    monkeypatch.setenv("SIREN_COMPARISON_MANIFEST", str(manifest))
    loaded = load_comparisons()
    assert loaded[0].title == "Custom Clip"
    assert loaded[0].original == orig
    assert loaded[0].archive == arch
    assert loaded[0].available is True
    assert len(loaded) == len(BUILTIN_COMPARISONS) + 1


def test_cli_inspect_json(tmp_path, capsys):
    sparse_path = tmp_path / "cli_sample.neura"
    with zipfile.ZipFile(sparse_path, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "profile": "siren-sparse-residual-v1",
                    "version": 3,
                    "video": {"width": 320, "height": 180, "frames": 48, "fps_num": 24, "fps_den": 1},
                }
            ),
        )
    rc = cli_main(["inspect", str(sparse_path), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["profile"] == "siren-sparse-residual-v1"
    assert out["version"] == 3
    assert out["is_zip_archive"] is True
