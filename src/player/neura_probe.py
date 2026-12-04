"""Unified format detection and metadata probing for all .neura container lineages."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict, Optional
import zipfile


class NeuraKind(str, Enum):
    """Supported .neura container and archive formats."""

    NEURAL_V1 = "neur-v1"
    NEURAL_V2 = "neu2-v2"
    HYBRID_MVP = "siren-hybrid-mvp-v1"
    SPARSE_RESIDUAL = "siren-sparse-residual-v1"


@dataclass(frozen=True)
class NeuraDescriptor:
    """Typed inspection result for a .neura file without decoding its media."""

    path: Path
    kind: NeuraKind
    is_zip_archive: bool
    profile: str
    version: int
    file_size: int
    manifest: Optional[Dict[str, Any]] = None

    @property
    def is_experimental_zip(self) -> bool:
        return self.is_zip_archive

    @property
    def is_hybrid_mvp(self) -> bool:
        return self.kind == NeuraKind.HYBRID_MVP

    @property
    def is_sparse_residual(self) -> bool:
        return self.kind == NeuraKind.SPARSE_RESIDUAL


def inspect_neura(path: str | Path) -> NeuraDescriptor:
    """Inspect a .neura file's magic bytes and manifest without extracting payloads."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f".neura file not found: {target}")

    size = target.stat().st_size
    with target.open("rb") as handle:
        magic = handle.read(4)

    if magic == b"NEU2":
        from src.player.neura_reader import NeuraReader

        header = NeuraReader.inspect_header(str(target))
        return NeuraDescriptor(
            path=target,
            kind=NeuraKind.NEURAL_V2,
            is_zip_archive=False,
            profile="neu2-neural-v2",
            version=int(header.get("version", 2)),
            file_size=size,
            manifest=header,
        )

    if magic == b"NEUR":
        from src.player.neura_reader import NeuraReader

        header = NeuraReader.inspect_header(str(target))
        return NeuraDescriptor(
            path=target,
            kind=NeuraKind.NEURAL_V1,
            is_zip_archive=False,
            profile="neur-neural-v1",
            version=1,
            file_size=size,
            manifest=header,
        )

    if magic[:2] == b"PK" and zipfile.is_zipfile(target):
        with zipfile.ZipFile(target, "r") as archive:
            try:
                info = archive.getinfo("manifest.json")
            except KeyError as exc:
                raise ValueError("ZIP .neura archive is missing manifest.json") from exc
            if info.file_size > 16_384:
                raise ValueError("Manifest exceeds profile limit")
            manifest = json.loads(archive.read("manifest.json"))

        profile = manifest.get("profile")
        version = int(manifest.get("version", 1))
        if profile == NeuraKind.HYBRID_MVP.value:
            kind = NeuraKind.HYBRID_MVP
        elif profile == NeuraKind.SPARSE_RESIDUAL.value:
            kind = NeuraKind.SPARSE_RESIDUAL
        else:
            raise ValueError(f"Unsupported experimental .neura profile: {profile!r}")

        return NeuraDescriptor(
            path=target,
            kind=kind,
            is_zip_archive=True,
            profile=str(profile),
            version=version,
            file_size=size,
            manifest=manifest,
        )

    raise ValueError(f"Unknown .neura magic bytes: {magic!r}")
