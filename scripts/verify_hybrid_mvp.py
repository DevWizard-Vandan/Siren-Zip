"""Audit a hybrid archive against its source and save reproducible measurements.

RGB PSNR is measured after OpenCV decoding. Native comparisons upscale the
960x540 reconstruction; this does not recover original 4K detail. Timings cover
base decoding, optional neural correction and RGB output, excluding GUI/audio.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hybrid.enhancer import enhance_frame
from src.hybrid.package import HybridReader


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audio_hash(path: Path) -> tuple[str, int]:
    # Hash decoded samples, including channel order. Do not hash Ogg framing:
    # remuxing can change page serial numbers without changing the audio.
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
         "-vn", "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"],
        check=True, capture_output=True,
    )
    return hashlib.sha256(result.stdout).hexdigest(), len(result.stdout)


def psnr(sse: float, values: int) -> float:
    return 10 * math.log10(255**2 / max(sse / values, 1e-12))


def benchmark(reader: HybridReader, device: torch.device, frames: int, base_only: bool) -> dict:
    capture = reader.open_capture()
    model = None if base_only else reader.make_model(device)
    times = []
    enhanced = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        for index in range(min(frames + 5, reader.manifest["video"]["frames"])):
            started = time.perf_counter()
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError("Base ended during benchmark")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if model is not None and reader.enhance_at(index):
                rgb = enhance_frame(model, rgb, device)
                if index >= 5:
                    enhanced += 1
            if device.type == "cuda":
                torch.cuda.synchronize()
            if index >= 5:
                times.append((time.perf_counter() - started) * 1000)
    finally:
        capture.release()
    if not times:
        raise ValueError("Benchmark needs more than five source frames")
    mean = float(np.mean(times))
    result = {"device": str(device), "base_only": base_only, "frames": len(times), "enhanced_frames": enhanced,
              "cpu_threads": torch.get_num_threads(), "mean_ms": mean,
              "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
              "throughput_fps": 1000 / mean, "excludes": "GUI, audio and presentation"}
    if device.type == "cuda":
        result["peak_allocated_vram_mib"] = torch.cuda.max_memory_allocated() / 1024**2
    return result


def audit(path: Path, source_path: Path, report_path: Path, benchmark_frames: int) -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with HybridReader(path) as reader:
        source_sha = file_hash(source_path)
        if source_sha != reader.manifest["source_sha256"]:
            raise ValueError("Reference is not the source recorded in the archive")
        source_audio_hash, source_audio_bytes = audio_hash(source_path)
        archive_audio_hash, archive_audio_bytes = audio_hash(reader.audio_path)
        if (source_audio_hash, source_audio_bytes) != (archive_audio_hash, archive_audio_bytes):
            raise ValueError("Decoded audio differs from the source")
        video = reader.manifest["video"]
        width, height = video["width"], video["height"]
        source = cv2.VideoCapture(str(source_path))
        base = reader.open_capture()
        model = reader.make_model(device)
        errors = {name: 0.0 for name in ("base_540", "gated_540", "base_native", "gated_native")}
        frame_scores = {name: [] for name in errors}
        counts = {"540": 0, "native": 0}
        enabled = 0
        regressions = 0
        try:
            for index in range(video["frames"]):
                source_ok, source_bgr = source.read()
                base_ok, base_bgr = base.read()
                if not source_ok or not base_ok:
                    raise RuntimeError(f"Video ended before frame {index}")
                native = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
                reference = cv2.resize(native, (width, height), interpolation=cv2.INTER_AREA)
                decoded = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
                improved = decoded
                if reader.enhance_at(index):
                    improved = enhance_frame(model, decoded, device)
                    enabled += 1
                native_size = (native.shape[1], native.shape[0])
                pairs = {"base_540": (reference, decoded), "gated_540": (reference, improved),
                         "base_native": (native, cv2.resize(decoded, native_size, interpolation=cv2.INTER_LINEAR)),
                         "gated_native": (native, cv2.resize(improved, native_size, interpolation=cv2.INTER_LINEAR))}
                frame_errors = {}
                for name, (target, reconstruction) in pairs.items():
                    error = cv2.norm(target, reconstruction, cv2.NORM_L2SQR)
                    errors[name] += error
                    frame_errors[name] = error
                    frame_scores[name].append(psnr(error, target.size))
                regressions += frame_errors["gated_540"] > frame_errors["base_540"]
                counts["540"] += reference.size
                counts["native"] += native.size
                if index % 100 == 0:
                    print(f"Audited {index + 1}/{video['frames']} frames", flush=True)
            if source.read()[0] or base.read()[0]:
                raise RuntimeError("Video has more frames than the manifest")
        finally:
            source.release()
            base.release()
        scores = {name: {"global_rgb_psnr_db": psnr(error, counts[name.split('_')[1]]),
                         "mean_frame_rgb_psnr_db": float(np.mean(frame_scores[name])),
                         "worst_frame_rgb_psnr_db": float(np.min(frame_scores[name]))}
                  for name, error in errors.items()}
        del model
        measurements = []
        if benchmark_frames:
            for mode in (True, False):
                measurements.append(benchmark(reader, device, benchmark_frames, mode))
            if device.type == "cuda":
                measurements.append(benchmark(reader, torch.device("cpu"), benchmark_frames, False))
        report = {
            "profile": reader.manifest["profile"], "source": str(source_path.resolve()),
            "archive": str(path.resolve()), "source_sha256": source_sha,
            "archive_sha256": file_hash(path), "source_bytes": source_path.stat().st_size,
            "archive_bytes": path.stat().st_size, "size_ratio": path.stat().st_size / source_path.stat().st_size,
            "payload_bytes": {name: entry["size"] for name, entry in reader.manifest["members"].items()},
            "frames": video["frames"], "enhanced_frames": enabled,
            "540p_regressing_frames": regressions,
            "audio": {"decoded_float32_sha256": archive_audio_hash, "pcm_bytes": archive_audio_bytes,
                      "identical_to_source": True, "scope": "first Opus track, native rate/channel layout"},
            "quality": scores, "benchmark": measurements,
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "torch": torch.__version__, "opencv": cv2.__version__,
                            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
            "limitations": ["One training/source clip; not held-out evaluation", "Native output is upscaled 960x540",
                            "No perceptual, HDR, energy or mobile validation", "Benchmark is not end-to-end playback"],
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("runs/hybrid_mvp_report.json"))
    parser.add_argument("--benchmark-frames", type=int, default=1000, help="Frames after five warmup frames; default covers the whole clip")
    args = parser.parse_args()
    if args.benchmark_frames < 0:
        raise ValueError("Benchmark frame count must be nonnegative")
    audit(args.file, args.source, args.report, args.benchmark_frames)


if __name__ == "__main__":
    main()
