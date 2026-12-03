"""Experimental sparse spatial correction profile, separate from neural MVP.

Stores four low-frequency DCT coefficients per RGB channel on selected 16x16
tiles. This is a known type of residual coding, not a novelty claim. The
encoder's selection uses native distortion; the decoder needs no source video.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import zstandard as zstd

from src.hybrid.package import _extract_verified_media, _validate_video
from src.hybrid.audio_payload import audio_layout, format_from_codec
from src.hybrid.media_capture import BT709_COLOR, BT709_RGB, LEGACY_RGB, PyAVCapture
from src.hybrid.fitted_filter import MODEL_ID as FILTER_ID, MODEL_BYTES, apply_filter, decode_filter
from fractions import Fraction
from src.hybrid.timeline import timeline_fields, video_start as read_video_start


PROFILE = "siren-sparse-residual-v1"
BLOCK = 16
QUANT = 4.0
RECORD = np.dtype([("frame", "<u4"), ("tile", "<u2"), ("coefficients", "<i2", (3, 4))])
MAX_RECORDS = 1_000_000
axis = np.arange(BLOCK, dtype=np.float32)
dc = np.ones(BLOCK, dtype=np.float32) / math.sqrt(BLOCK)
ac = np.sqrt(2.0 / BLOCK) * np.cos(np.pi * (2 * axis + 1) / (2 * BLOCK))
BASES = np.stack([np.outer(dc, dc), np.outer(dc, ac), np.outer(ac, dc), np.outer(ac, ac)]).astype(np.float32)


def encode_records(records: np.ndarray) -> bytes:
    if records.dtype != RECORD or len(records) > MAX_RECORDS:
        raise ValueError("Invalid residual records")
    return struct.pack("<4sI", b"SPR1", len(records)) + zstd.ZstdCompressor(level=9).compress(records.tobytes())


def decode_records(blob: bytes, video: dict) -> np.ndarray:
    if len(blob) < 8:
        raise ValueError("Truncated sparse residual header")
    magic, count = struct.unpack("<4sI", blob[:8])
    if magic != b"SPR1" or count > MAX_RECORDS:
        raise ValueError("Invalid sparse residual header")
    expected = count * RECORD.itemsize
    if zstd.frame_content_size(blob[8:]) != expected:
        raise ValueError("Residual expanded size differs from record count")
    data = zstd.ZstdDecompressor().decompress(blob[8:], max_output_size=max(1, expected))
    if len(data) != expected:
        raise ValueError("Residual record count differs from payload")
    records = np.frombuffer(data, dtype=RECORD).copy()
    tiles = math.ceil(video["width"] / BLOCK) * math.ceil(video["height"] / BLOCK)
    if tiles > 65536 or np.any(records["frame"] >= video["frames"]) or np.any(records["tile"] >= tiles):
        raise ValueError("Residual coordinates exceed video geometry")
    order = records["frame"].astype(np.uint64) * tiles + records["tile"]
    if len(order) > 1 and np.any(order[1:] <= order[:-1]):
        raise ValueError("Residual records must be unique and sorted")
    return records


def correction(coefficients: np.ndarray) -> np.ndarray:
    return np.einsum("ck,kyx->yxc", coefficients.astype(np.float32) * QUANT, BASES, optimize=True)


def corrected_tile(base: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    delta = correction(coefficients)[:base.shape[0], :base.shape[1]]
    return np.clip(np.rint(base.astype(np.float32) + delta), 0, 255).astype(np.uint8)


def apply_records(rgb: np.ndarray, records: np.ndarray) -> np.ndarray:
    if not len(records):
        return rgb
    result = rgb.copy()
    columns = math.ceil(rgb.shape[1] / BLOCK)
    for record in records:
        y, x = divmod(int(record["tile"]), columns)
        y, x = y * BLOCK, x * BLOCK
        tile = result[y:y + BLOCK, x:x + BLOCK]
        result[y:y + BLOCK, x:x + BLOCK] = corrected_tile(tile, record["coefficients"])
    return result


def pack_sparse(output: Path, video_bytes: bytes, audio: bytes, blob: bytes, video: dict, source_sha: str, codec: str,
                audio_format: str = "opus", rgb_contract: str = LEGACY_RGB,
                fitted_filter: bytes | None = None, filter_gate: bytes | None = None,
                video_start: Fraction = Fraction(0), *, check_cancel=None) -> int:
    _validate_video(video)
    if rgb_contract not in (LEGACY_RGB, BT709_RGB):
        raise ValueError("Unsupported RGB decoding contract")
    timeline = timeline_fields(video_start)
    matroska_opus = audio_format == "opus-mka"
    if (video_start or matroska_opus) and (rgb_contract != BT709_RGB or fitted_filter is not None):
        raise ValueError("Offset timing requires the BT.709 reference profile without a fitted filter")
    decode_records(blob, video)
    audio_name, audio_codec = audio_layout(audio_format)
    if (audio_name is None and audio) or (audio_name is not None and not audio):
        raise ValueError("Audio bytes do not match the selected archive layout")
    blobs = {"video.mp4": video_bytes, "residual.bin": blob}
    if audio_name is not None:
        blobs[audio_name] = audio
    version = 3 if rgb_contract == BT709_RGB else (1 if audio_format == "opus" else 2)
    if video_start:
        version = 5
    if matroska_opus:
        version = 6
    if fitted_filter is not None:
        if rgb_contract != BT709_RGB or len(decode_records(blob, video)):
            raise ValueError("Fitted filters require BT.709 and an empty spatial residual")
        decode_filter(fitted_filter)
        if filter_gate is None or len(filter_gate) != math.ceil(video["frames"] / 8):
            raise ValueError("Fitted filter requires one gate bit per frame")
        blobs.update({"filter.bin": fitted_filter, "filter_gate.bin": filter_gate})
        version = 4
    elif filter_gate is not None:
        raise ValueError("Filter gate requires filter coefficients")
    members = {}
    for name, data in blobs.items():
        if isinstance(data, Path):
            digest = hashlib.sha256()
            size = 0
            with data.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    if check_cancel is not None:
                        check_cancel()
                    digest.update(chunk)
                    size += len(chunk)
            members[name] = {"bytes": size, "sha256": digest.hexdigest()}
        else:
            members[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {"profile": PROFILE, "version": version, "source_sha256": source_sha, "video": video,
                "codec": codec, "audio_codec": audio_codec, "block": BLOCK, "quantization": QUANT,
                "coefficient_order": [[0, 0], [0, 1], [1, 0], [1, 1]],
                "selection": "native-rgb-sse-gain-per-uncompressed-record-byte",
                "members": members}
    if version >= 3:
        manifest["color"] = dict(BT709_COLOR)
    if version in (5, 6):
        manifest["timeline"] = timeline
    if version == 4:
        manifest["postfilter"] = FILTER_ID
    with zipfile.ZipFile(output, "x") as archive:
        archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True, separators=(",", ":")), compress_type=zipfile.ZIP_DEFLATED)
        for name, data in blobs.items():
            if isinstance(data, Path):
                info = zipfile.ZipInfo(name)
                info.file_size = members[name]["bytes"]
                with data.open("rb") as source, archive.open(info, "w") as member:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        if check_cancel is not None:
                            check_cancel()
                        member.write(chunk)
            else:
                archive.writestr(name, data, compress_type=zipfile.ZIP_STORED)
    return output.stat().st_size


class SparseReader:
    def __init__(self, path: Path, check_cancel=None) -> None:
        self.archive = zipfile.ZipFile(path)
        self._temporary = tempfile.TemporaryDirectory(prefix="siren_sparse_")
        try:
            names = self.archive.namelist()
            if "manifest.json" not in names or self.archive.getinfo("manifest.json").file_size > 16384:
                raise ValueError("Unexpected sparse container members or manifest size")
            self.manifest = json.loads(self.archive.read("manifest.json"))
            manifest = self.manifest
            version = manifest.get("version")
            audio_name, _ = audio_layout(format_from_codec(manifest.get("audio_codec")))
            if (manifest.get("profile") != PROFILE or version not in (1, 2, 3, 4, 5, 6) or manifest.get("block") != BLOCK
                    or (version == 1 and manifest.get("audio_codec") != "opus-ogg-copy")
                    or ((version == 6) != (manifest.get("audio_codec") == "opus-matroska-copy"))
                    or manifest.get("quantization") != QUANT
                    or manifest.get("coefficient_order") != [[0, 0], [0, 1], [1, 0], [1, 1]]):
                raise ValueError("Unsupported sparse profile")
            if ((version >= 3 and manifest.get("color") != BT709_COLOR)
                    or (version < 3 and "color" in manifest)):
                raise ValueError("Unsupported sparse color contract")
            if ((version == 4 and manifest.get("postfilter") != FILTER_ID)
                    or (version != 4 and "postfilter" in manifest)):
                raise ValueError("Unsupported fitted filter contract")
            self.rgb_contract = BT709_RGB if version >= 3 else LEGACY_RGB
            self.video_start = read_video_start(manifest)
            _validate_video(manifest["video"])
            limits = {"video.mp4": 2_000_000_000, "residual.bin": 32_000_000}
            if version == 4:
                limits.update({"filter.bin": MODEL_BYTES, "filter_gate.bin": math.ceil(manifest["video"]["frames"] / 8)})
            if audio_name is not None:
                limits[audio_name] = 500_000_000
            expected = {"manifest.json", *limits}
            if len(names) != len(expected) or set(names) != expected:
                raise ValueError("Unexpected sparse container members")
            if set(manifest["members"]) != set(limits):
                raise ValueError("Unexpected sparse member metadata")
            folder = Path(self._temporary.name)
            self.base_path = folder / "video.mp4"
            self.audio_path = folder / audio_name if audio_name is not None else None
            data = {}
            for name, limit in limits.items():
                metadata = manifest["members"][name]
                entry = self.archive.getinfo(name)
                size = entry.file_size
                if not 0 < size <= limit or size != metadata["bytes"]:
                    raise ValueError(f"Invalid {name} size")
                if name in ("video.mp4", audio_name):
                    _extract_verified_media(self.archive, entry, folder / name, metadata["sha256"], check_cancel)
                    continue
                data[name] = self.archive.read(name)
                if hashlib.sha256(data[name]).hexdigest() != metadata["sha256"]:
                    raise ValueError(f"Corrupt {name}")
            self.records = decode_records(data["residual.bin"], manifest["video"])
            self.filter_coefficients = decode_filter(data["filter.bin"]) if version == 4 else None
            self.filter_gate = data.get("filter_gate.bin")
            if version == 4 and (len(self.records) or len(self.filter_gate) != limits["filter_gate.bin"]):
                raise ValueError("Invalid fitted filter residual or gate length")
            self.offsets = np.searchsorted(self.records["frame"], np.arange(manifest["video"]["frames"] + 1))
        except Exception:
            self.close()
            raise

    def make_model(self, device):
        return None

    def enhance_at(self, index: int) -> bool:
        if not 0 <= index < self.manifest["video"]["frames"]:
            raise IndexError(index)
        if self.filter_gate is not None:
            return bool(self.filter_gate[index // 8] & (1 << (index % 8)))
        return self.offsets[index + 1] > self.offsets[index]

    def reconstruct(self, index: int, rgb: np.ndarray, model=None, device=None) -> np.ndarray:
        if not 0 <= index < self.manifest["video"]["frames"]:
            raise IndexError(index)
        if self.filter_coefficients is not None:
            return apply_filter(rgb, self.filter_coefficients) if self.enhance_at(index) else rgb
        return apply_records(rgb, self.records[self.offsets[index]:self.offsets[index + 1]])

    def open_capture(self):
        video = self.manifest["video"]
        capture = (PyAVCapture(self.base_path, video["frames"], Fraction(video["fps_num"], video["fps_den"]),
                               rgb_contract=self.rgb_contract) if self.rgb_contract == BT709_RGB
                   else cv2.VideoCapture(str(self.base_path)))
        if not capture.isOpened() or (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (video["width"], video["height"]):
            capture.release()
            raise ValueError("Sparse base cannot be decoded at its recorded geometry")
        return capture

    def close(self):
        self.archive.close()
        self._temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
