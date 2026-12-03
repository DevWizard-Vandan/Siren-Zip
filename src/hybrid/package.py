"""Self-contained experimental .neura hybrid profile.

This profile is deliberately separate from the earlier NEU2 neural-only format.
ZIP provides framing and CRCs; SHA-256 and strict member validation protect
the profile's media and model dependencies. ZIP itself is not the innovation.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import zipfile
from pathlib import Path

import cv2
import torch

from src.hybrid.enhancer import MODEL_ID, ResidualEnhancer, enhance_frame, load_model


PROFILE = "siren-hybrid-mvp-v1"
MEMBERS = ("base.mp4", "audio.opus", "enhancer.npz", "gate.bin")
MEMBER_LIMITS = {"base.mp4": 2_000_000_000, "audio.opus": 500_000_000,
                 "enhancer.npz": 100_000, "gate.bin": 125_000}


def _validate_video(video: dict) -> None:
    fields = ("width", "height", "frames", "fps_num", "fps_den")
    if not isinstance(video, dict) or any(type(video.get(key)) is not int for key in fields):
        raise ValueError("Video dimensions and timing must be integers")
    if not (0 < video["width"] <= 4096 and 0 < video["height"] <= 2160 and 0 < video["frames"] <= 1_000_000):
        raise ValueError("Invalid video geometry or frame count")
    if video["fps_den"] <= 0 or not 0 < video["fps_num"] / video["fps_den"] <= 120:
        raise ValueError("Invalid frame rate")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_verified_media(archive, entry, destination, expected_sha256, check_cancel=None):
    """Copy a size-validated media member privately in bounded chunks."""
    digest = hashlib.sha256()
    with archive.open(entry) as source, destination.open("xb") as output:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            if check_cancel is not None:
                check_cancel()
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"Corrupt {entry.filename} payload")


def write_package(
    output: Path,
    base_video: bytes,
    audio: bytes,
    model: bytes,
    gate: bytes,
    *,
    width: int,
    height: int,
    fps_num: int,
    fps_den: int,
    frames: int,
    source_sha256: str,
) -> int:
    if output.exists():
        raise FileExistsError(output)
    if not all((base_video, audio, model, gate)):
        raise ValueError("The base, audio, model and gate must all be present")
    video = {"width": width, "height": height, "fps_num": fps_num, "fps_den": fps_den, "frames": frames}
    _validate_video(video)
    if len(gate) != math.ceil(frames / 8):
        raise ValueError("The enhancement gate must contain one bit per frame")
    blobs = dict(zip(MEMBERS, (base_video, audio, model, gate)))
    if any(len(data) > MEMBER_LIMITS[name] for name, data in blobs.items()):
        raise ValueError("Payload exceeds hybrid profile size limit")
    manifest = {
        "profile": PROFILE,
        "version": 1,
        "source_sha256": source_sha256,
        "video": video,
        "base_codec": "h264-mp4-yuv420p",
        "audio_codec": "opus-ogg-copy",
        "model_id": MODEL_ID,
        "gate": "little-endian-bits-one-means-enhance",
        "members": {name: {"size": len(data), "sha256": _digest(data)} for name, data in blobs.items()},
        "limits": "SDR 8-bit; 960x540 learned/displayed frames; no HDR or spatial-audio decoder",
    }
    try:
        with zipfile.ZipFile(output, "x", allowZip64=False) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True, separators=(",", ":")), compress_type=zipfile.ZIP_DEFLATED)
            for name, data in blobs.items():
                archive.writestr(name, data, compress_type=zipfile.ZIP_STORED)
        return output.stat().st_size
    except Exception:
        output.unlink(missing_ok=True)
        raise


class HybridReader:
    def __init__(self, path: Path, check_cancel=None) -> None:
        self.archive = zipfile.ZipFile(path, "r")
        self._temporary = tempfile.TemporaryDirectory(prefix="siren_hybrid_")
        try:
            names = self.archive.namelist()
            if len(names) != 5 or set(names) != {"manifest.json", *MEMBERS}:
                raise ValueError("Unexpected or repeated hybrid container members")
            info = self.archive.getinfo("manifest.json")
            if info.file_size > 16_384:
                raise ValueError("Manifest exceeds profile limit")
            self.manifest = json.loads(self.archive.read("manifest.json"))
            if self.manifest.get("profile") != PROFILE or self.manifest.get("version") != 1:
                raise ValueError("Unsupported .neura hybrid profile")
            if self.manifest.get("model_id") != MODEL_ID:
                raise ValueError("Unsupported enhancement model")
            if (self.manifest.get("base_codec") != "h264-mp4-yuv420p"
                    or self.manifest.get("audio_codec") != "opus-ogg-copy"
                    or self.manifest.get("gate") != "little-endian-bits-one-means-enhance"):
                raise ValueError("Unsupported hybrid media or gate encoding")
            video = self.manifest["video"]
            _validate_video(video)
            metadata = self.manifest["members"]
            if set(metadata) != set(MEMBERS):
                raise ValueError("Missing member metadata")
            folder = Path(self._temporary.name)
            self.base_path = folder / "base.mp4"
            self.audio_path = folder / "audio.opus"
            for name in MEMBERS:
                entry = self.archive.getinfo(name)
                if not 0 < entry.file_size <= MEMBER_LIMITS[name] or entry.file_size != metadata[name]["size"]:
                    raise ValueError(f"Invalid {name} size")
                expected = metadata[name]["sha256"]
                if name in ("base.mp4", "audio.opus"):
                    _extract_verified_media(self.archive, entry, folder / name, expected, check_cancel)
                elif _digest(self.archive.read(name)) != expected:
                    raise ValueError(f"Corrupt {name} payload")
            self.gate = self.archive.read("gate.bin")
            if len(self.gate) != math.ceil(video["frames"] / 8):
                raise ValueError("Enhancement gate length does not match frames")
        except Exception:
            self.close()
            raise

    def enhance_at(self, frame_index: int) -> bool:
        frames = self.manifest["video"]["frames"]
        if frame_index < 0 or frame_index >= frames:
            raise IndexError(frame_index)
        return bool(self.gate[frame_index // 8] & (1 << (frame_index % 8)))

    def make_model(self, device: torch.device) -> ResidualEnhancer:
        return load_model(self.archive.read("enhancer.npz"), device)

    def reconstruct(self, index, rgb, model=None, device=None):
        return enhance_frame(model, rgb, device) if model is not None and self.enhance_at(index) else rgb

    def open_capture(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(str(self.base_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError("Could not decode the hybrid base video")
        video = self.manifest["video"]
        if (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (video["width"], video["height"]):
            capture.release()
            raise ValueError("Base video geometry differs from the manifest")
        return capture

    def close(self) -> None:
        self.archive.close()
        self._temporary.cleanup()

    def __enter__(self) -> "HybridReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def open_archive(path: Path, check_cancel=None):
    """Select a supported experimental profile; readers validate all contents."""
    with zipfile.ZipFile(path) as archive:
        if archive.getinfo("manifest.json").file_size > 16384:
            raise ValueError("Manifest exceeds profile limit")
        profile = json.loads(archive.read("manifest.json")).get("profile")
    if profile == PROFILE:
        return HybridReader(path, check_cancel)
    from src.hybrid.sparse_residual import PROFILE as SPARSE_PROFILE, SparseReader
    if profile == SPARSE_PROFILE:
        return SparseReader(path, check_cancel)
    raise ValueError("Unsupported experimental .neura profile")
