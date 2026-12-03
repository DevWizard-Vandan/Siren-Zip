"""Fit a conventional base plus sparse DCT corrections under a total byte cap.

Heuristic encoder: rank candidate tiles by independently measured native RGB
error reduction, then fit an entropy-compressed prefix to the complete archive
budget. Final combined corrections are decoded and audited, because neighboring
tiles interact under enlargement. No compression or patent novelty is implied.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.benchmark_matched_size import fit_control, save_json
from scripts.verify_hybrid_mvp import audio_hash, file_hash, psnr
from src.hybrid.package import open_archive
from src.hybrid.audio_payload import audio_layout, format_from_codec
from src.hybrid.sparse_residual import BASES, BLOCK, QUANT, RECORD, SparseReader, corrected_tile, encode_records, pack_sparse


def tile_view(rgb: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    rows, columns = math.ceil(height / BLOCK), math.ceil(width / BLOCK)
    padded = np.pad(rgb, ((0, rows * BLOCK - height), (0, columns * BLOCK - width), (0, 0)), mode="edge")
    return padded.reshape(rows, BLOCK, columns, BLOCK, 3).transpose(0, 2, 1, 3, 4).reshape(-1, BLOCK, BLOCK, 3)


def native_gain(native: np.ndarray, base: np.ndarray, tile: int, coefficients: np.ndarray) -> float:
    height, width = base.shape[:2]
    if native.shape[0] % height or native.shape[1] % width:
        raise ValueError("Native crop evaluation currently requires integer enlargement factors")
    sy, sx = native.shape[0] // height, native.shape[1] // width
    y, x = divmod(tile, math.ceil(width / BLOCK))
    y, x = y * BLOCK, x * BLOCK
    end_y, end_x = min(height, y + BLOCK), min(width, x + BLOCK)
    lo_y, lo_x, hi_y, hi_x = max(0, y - 1), max(0, x - 1), min(height, end_y + 1), min(width, end_x + 1)
    before = base[lo_y:hi_y, lo_x:hi_x]
    after = before.copy()
    after[y - lo_y:end_y - lo_y, x - lo_x:end_x - lo_x] = corrected_tile(base[y:end_y, x:end_x], coefficients)
    target = native[lo_y * sy:hi_y * sy, lo_x * sx:hi_x * sx]
    size = ((hi_x - lo_x) * sx, (hi_y - lo_y) * sy)
    return (cv2.norm(target, cv2.resize(before, size, interpolation=cv2.INTER_LINEAR), cv2.NORM_L2SQR)
            - cv2.norm(target, cv2.resize(after, size, interpolation=cv2.INTER_LINEAR), cv2.NORM_L2SQR))


def candidates(source_path: Path, base_path: Path, geometry: dict, top_per_frame: int) -> tuple[np.ndarray, np.ndarray]:
    source, base = cv2.VideoCapture(str(source_path)), cv2.VideoCapture(str(base_path))
    records, gains = [], []
    try:
        if not source.isOpened() or not base.isOpened():
            raise RuntimeError("Could not open residual training media")
        for frame in range(geometry["frames"]):
            source_ok, native_bgr = source.read()
            base_ok, base_bgr = base.read()
            if not source_ok or not base_ok:
                raise RuntimeError(f"Source/base ended at frame {frame}")
            native = cv2.cvtColor(native_bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != (geometry["height"], geometry["width"]):
                raise ValueError("Base geometry differs from experiment")
            target = cv2.resize(native, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
            inputs, targets = tile_view(rgb), tile_view(target)
            difference = targets.astype(np.float32) - inputs.astype(np.float32)
            transformed = difference.transpose(0, 3, 1, 2).reshape(-1, BLOCK * BLOCK) @ BASES.reshape(4, -1).T
            coefficients = np.clip(np.rint(transformed / QUANT), -32768, 32767).astype(np.int16).reshape(-1, 3, 4)
            delta = (coefficients.astype(np.float32).reshape(-1, 4) * QUANT @ BASES.reshape(4, -1)).reshape(-1, 3, BLOCK, BLOCK).transpose(0, 2, 3, 1)
            improved = np.clip(np.rint(inputs.astype(np.float32) + delta), 0, 255).astype(np.uint8)
            errors_before = targets.astype(np.int32) - inputs.astype(np.int32)
            errors_after = targets.astype(np.int32) - improved.astype(np.int32)
            working_gains = np.sum(errors_before**2 - errors_after**2, axis=(1, 2, 3), dtype=np.int64)
            top = np.argsort(working_gains)[-top_per_frame:][::-1]
            for tile in top:
                if working_gains[tile] <= 0:
                    continue
                gain = native_gain(native, rgb, int(tile), coefficients[tile])
                if gain > 0:
                    record = np.zeros((), dtype=RECORD)
                    record["frame"], record["tile"], record["coefficients"] = frame, tile, coefficients[tile]
                    records.append(record)
                    gains.append(gain)
            if frame % 100 == 0:
                print(f"Residual candidates: {frame + 1}/{geometry['frames']} frames", flush=True)
        if source.read()[0] or base.read()[0]:
            raise RuntimeError("Source/base has more frames than the recorded experiment")
    finally:
        source.release()
        base.release()
    order = np.argsort(-np.asarray(gains), kind="stable")
    return np.asarray(records, dtype=RECORD)[order], np.asarray(gains, dtype=np.float64)[order]


def ordered(records: np.ndarray) -> np.ndarray:
    return records[np.lexsort((records["tile"], records["frame"]))]


def audit(path: Path, source_path: Path, benchmark: bool = False, per_frame_path: Path | None = None) -> dict:
    errors = {key: 0.0 for key in ("base_native", "corrected_native", "base_working", "corrected_working")}
    scores = {key: [] for key in errors}
    values = {"native": 0, "working": 0}
    regressing = []
    rows = []
    with SparseReader(path) as reader:
        if file_hash(source_path) != reader.manifest["source_sha256"]:
            raise ValueError("Sparse source identity mismatch")
        if reader.audio_path is None:
            streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(source_path)], text=True))["streams"]
            if any(stream["codec_type"] == "audio" for stream in streams):
                raise ValueError("Silent sparse archive drops source audio")
            audio_digest, pcm_bytes = None, None
        else:
            audio_digest, pcm_bytes = audio_hash(reader.audio_path)
            if (audio_digest, pcm_bytes) != audio_hash(source_path):
                raise ValueError("Sparse audio differs from source")
        geometry = reader.manifest["video"]
        from fractions import Fraction
        from src.hybrid.media_capture import BT709_RGB, PyAVCapture
        source = (PyAVCapture(source_path, geometry["frames"], Fraction(geometry["fps_num"], geometry["fps_den"]),
                              rgb_contract=reader.rgb_contract) if reader.rgb_contract == BT709_RGB
                  else cv2.VideoCapture(str(source_path)))
        base = reader.open_capture()
        try:
            for index in range(geometry["frames"]):
                ok_source, reference_bgr = source.read()
                ok_base, base_bgr = base.read()
                if not ok_source or not ok_base:
                    raise RuntimeError(f"Sparse audit media ended before frame {index}")
                native = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2RGB)
                rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
                target = cv2.resize(native, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
                corrected = reader.reconstruct(index, rgb)
                pairs = {"base_working": (target, rgb), "corrected_working": (target, corrected),
                         "base_native": (native, cv2.resize(rgb, (native.shape[1], native.shape[0]), interpolation=cv2.INTER_LINEAR)),
                         "corrected_native": (native, cv2.resize(corrected, (native.shape[1], native.shape[0]), interpolation=cv2.INTER_LINEAR))}
                frame_errors = {}
                for key, (reference, reconstruction) in pairs.items():
                    error = cv2.norm(reference, reconstruction, cv2.NORM_L2SQR)
                    errors[key] += error
                    scores[key].append(psnr(error, reference.size))
                    frame_errors[key] = error
                if frame_errors["corrected_native"] > frame_errors["base_native"]:
                    regressing.append(index)
                rows.append({"frame": index, **{key + "_sse": value for key, value in frame_errors.items()}})
                values["native"] += native.size
                values["working"] += target.size
                if index % 100 == 0:
                    print(f"Residual audit: {index + 1}/{geometry['frames']} frames", flush=True)
            if source.read()[0] or base.read()[0]:
                raise RuntimeError("Sparse audit found extra frames")
        finally:
            source.release()
            base.release()
        results = {key: {"global_rgb_psnr_db": psnr(error, values[key.split('_')[1]]),
                         "mean_frame_rgb_psnr_db": float(np.mean(scores[key])),
                         "worst_frame_rgb_psnr_db": float(np.min(scores[key]))} for key, error in errors.items()}
        if per_frame_path is not None:
            with per_frame_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        timings = {"base": [], "corrected": []}
        if benchmark:
            for mode in timings:
                base = reader.open_capture()
                try:
                    for index in range(geometry["frames"]):
                        started = time.perf_counter()
                        ok, bgr = base.read()
                        if not ok:
                            raise RuntimeError("Sparse benchmark base ended early")
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        if mode == "corrected":
                            reader.reconstruct(index, rgb)
                        if index >= 5:
                            timings[mode].append((time.perf_counter() - started) * 1000)
                finally:
                    base.release()
        decode = {}
        for mode, samples in timings.items():
            if samples:
                decode[mode] = {"frames": len(samples), "mean_ms": float(np.mean(samples)),
                                "p95_ms": float(np.percentile(samples, 95)), "p99_ms": float(np.percentile(samples, 99)),
                                "throughput_fps": 1000 / float(np.mean(samples)),
                                "fraction_above_60fps_deadline": float(np.mean(np.asarray(samples) > 1000 / 60))}
        return {"quality": results, "regressing_native_frames": regressing, "frames": geometry["frames"],
                "native_dimensions": {"width": native.shape[1], "height": native.shape[0]},
                "audio_identical": None if reader.audio_path is None else True, "audio_float32_sha256": audio_digest, "audio_pcm_bytes": pcm_bytes,
                "records": len(reader.records),
                "per_frame_csv_sha256": None if per_frame_path is None else file_hash(per_frame_path),
                "decode": None if not decode else {"modes": decode, "warmup_frames": 5,
                          "scope": "Separate sequential CPU passes: base decode + RGB, with/without sparse correction; GUI/audio/presentation excluded; not a CPU core or codec-thread cap"}}


def run(args) -> None:
    source, hybrid, folder, output = args.source.resolve(), args.hybrid.resolve(), args.output_dir.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    folder.mkdir(parents=True, exist_ok=True)
    config = {"source_sha256": file_hash(source), "hybrid_sha256": file_hash(hybrid), "codec": args.codec,
              "reserve_bytes": args.reserve_bytes, "top_per_frame": args.top_per_frame, "block": BLOCK, "quant": QUANT,
              "width": args.width, "height": args.height, "threads": args.threads}
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Experiment directory contains different settings")
    save_json(config_path, config)
    with open_archive(hybrid) as original:
        if original.manifest["source_sha256"] != config["source_sha256"]:
            raise ValueError("Hybrid/source identity mismatch")
        audio_format = format_from_codec(original.manifest["audio_codec"])
        audio_name, _ = audio_layout(audio_format)
        audio = b"" if audio_name is None else original.archive.read(audio_name)
        geometry = {**original.manifest["video"], "width": args.width, "height": args.height}
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(source)], text=True))["streams"][0]
    if probe["pix_fmt"] != "yuv420p" or probe.get("color_transfer") in ("arib-std-b67", "smpte2084"):
        raise ValueError("Sparse experiment only supports 8-bit SDR source video")
    if (probe["height"] % args.height or probe["width"] % args.width
            or probe["width"] * args.height != probe["height"] * args.width):
        raise ValueError("Sparse experiment requires source aspect ratio and integer enlargement")
    budget = hybrid.stat().st_size
    # This is an intermediate allocation, not a final matched-byte control.
    # Codec rate control can jump across a narrow target. Any shortfall here
    # becomes available to the correction layer; the complete archive remains
    # strictly capped and its actual bytes are reported.
    base = fit_control(source, folder / "base", geometry, args.codec, audio, config["source_sha256"],
                       budget - args.reserve_bytes - 1024, 0.01, 8, args.threads, audio_format=audio_format)
    candidate_path = folder / "candidates.npz"
    if candidate_path.exists():
        with np.load(candidate_path, allow_pickle=False) as saved:
            records, gains = saved["records"], saved["gains"]
    else:
        records, gains = candidates(source, Path(base["video_path"]), geometry, args.top_per_frame)
        np.savez_compressed(candidate_path, records=records, gains=gains)
    video_bytes = Path(base["video_path"]).read_bytes()
    with tempfile.TemporaryDirectory(prefix="siren_sparse_fit_") as temporary:
        cache = {}
        def candidate_size(count):
            if count not in cache:
                data = ordered(records[:count])
                blob = encode_records(data)
                path = Path(temporary) / f"candidate_{count}.neura"
                size = pack_sparse(path, video_bytes, audio, blob, geometry, config["source_sha256"], args.codec, audio_format=audio_format)
                cache[count] = size, path
            return cache[count]
        low, high, selected = 0, len(records), 0
        if candidate_size(0)[0] > budget:
            raise RuntimeError("Base leaves no residual budget")
        while low <= high:
            mid = (low + high) // 2
            if candidate_size(mid)[0] <= budget:
                selected = mid
                low = mid + 1
            else:
                high = mid - 1
        _, provisional = candidate_size(selected)
        measured = audit(provisional, source)
        selected_records = ordered(records[:selected])
        if measured["regressing_native_frames"]:
            selected_records = selected_records[~np.isin(selected_records["frame"], measured["regressing_native_frames"])]
        blob = encode_records(selected_records)
        size = pack_sparse(output, video_bytes, audio, blob, geometry, config["source_sha256"], args.codec, audio_format=audio_format)
        if size > budget:
            output.unlink()
            raise RuntimeError("Final sparse archive exceeds byte ceiling")
    final = audit(output, source, benchmark=True, per_frame_path=folder / "per_frame.csv")
    result = {"config": config, "archive": str(output), "archive_sha256": file_hash(output),
              "bytes": size, "source_size_ratio": size / source.stat().st_size, "byte_ceiling": budget,
              "base_control": base, "base_fit_tolerance": 0.01, "residual_bytes": len(blob), "candidate_records": len(records),
              "selected_before_pruning": selected, "pruned_frames": measured["regressing_native_frames"],
              **final, "environment": {"python": platform.python_version(), "platform": platform.platform(),
                         "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(), "numpy": np.__version__,
                         "zstandard": zstandard.__version__,
                         "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]},
              "limitations": ["One clip, one allocation", "Known sparse DCT residual building blocks",
                                       "Gain heuristic does not optimize marginal entropy bytes or temporal quality",
                                       "Working geometry is recorded; native geometry is measured against source",
                                       "No perceptual, HDR, energy, mobile or end-to-end 60 FPS validation"]}
    save_json(folder / "report.json", result)
    print(json.dumps({key: result[key] for key in ("bytes", "source_size_ratio", "residual_bytes", "records", "quality", "decode")}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("13 secs test video.mkv"))
    parser.add_argument("--hybrid", "--reference", dest="hybrid", type=Path, default=Path("shangchi_13s_hybrid_mvp.neura"), help="Verified archive supplies copied audio and the complete byte ceiling")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/sparse_residual_2026_10_02"))
    parser.add_argument("--output", type=Path, default=Path("shangchi_13s_sparse_residual.neura"))
    parser.add_argument("--codec", choices=("h264", "hevc", "av1"), default="av1")
    parser.add_argument("--reserve-bytes", type=int, default=65536)
    parser.add_argument("--top-per-frame", type=int, default=64)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.top_per_frame <= 256 or not 1024 <= args.reserve_bytes <= 500_000:
        raise ValueError("Invalid sparse candidate/budget setting")
    _video = {"width": args.width, "height": args.height, "fps_num": 24, "fps_den": 1, "frames": 1}
    from src.hybrid.package import _validate_video
    _validate_video(_video)
    if args.width % 2 or args.height % 2 or args.threads < 1:
        raise ValueError("Invalid encoding geometry or thread count")
    cv2.setNumThreads(args.threads)
    run(args)


if __name__ == "__main__":
    main()
