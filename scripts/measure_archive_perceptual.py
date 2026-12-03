"""Measure actual reconstructed sparse archives, including every correction.

Streams decoder RGB into FFmpeg instead of measuring only the base MP4. Legacy
profiles use inverse BT.601 for compatibility RGB; version 3 uses BT.709 RGB
and inverse BT.709. No re-encoded viewing copy is required.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
from scripts.benchmark_matched_size import save_json
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.sparse_residual import SparseReader
from src.hybrid.media_capture import BT709_RGB


def measure(archive: Path, source: Path, folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    archive_sha, source_sha = file_hash(archive), file_hash(source)
    with SparseReader(archive) as reader:
        if source_sha != reader.manifest["source_sha256"]:
            raise ValueError("Perceptual reference differs from archive source")
        geometry = reader.manifest["video"]
        probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(source)], text=True))["streams"][0]
        if (probe["pix_fmt"] != "yuv420p" or probe.get("color_space") != "bt709"
                or probe.get("color_transfer") != "bt709" or probe.get("color_primaries") != "bt709"):
            raise ValueError("This perceptual protocol requires explicitly tagged 8-bit SDR BT.709")
        bt709 = reader.rgb_contract == BT709_RGB
        inverse_matrix = "bt709" if bt709 else "bt601"
        config = {"schema": 3 if bt709 else 2, "archive_sha256": archive_sha, "source_sha256": source_sha,
                  "frames": geometry["frames"], "geometry": geometry, "native": [probe["width"], probe["height"]],
                  "reconstruction": "SparseReader: OpenCV RGB base plus actual selected DCT corrections",
                  "conversion": "Inverse OpenCV BT.601 matrix: compatibility RGB full-range to limited-range YUV code values, retag BT.709; FFmpeg bilinear enlargement",
                  "model": "vmaf_v0.6.1", "subsampling": 1, "vmaf_threads": 4,
                  "timing": "same rational frame-index timebase; setpts=N"}
        if bt709:
            if probe.get("color_range") != "tv":
                raise ValueError("BT.709 metric protocol requires explicitly limited-range source")
            config["reconstruction"] = "SparseReader: PyAV explicit BT.709 RGB plus actual selected DCT corrections"
            config["conversion"] = "Full-range gamma-encoded BT.709 RGB to limited-range BT.709 YUV; FFmpeg bilinear enlargement"
            config["rgb_contract"] = reader.rgb_contract
        if reader.manifest.get("version") == 4:
            config["schema"] = 4
            config["reconstruction"] = "SparseReader: BT.709 RGB with the stored quantized 3x3 filter and frame gate"
        path = folder / "perceptual_metrics.json"
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached["config"] != config or file_hash(folder / "vmaf_frames.json") != cached["frame_log_sha256"]:
                raise ValueError("Cached reconstruction metrics changed")
            return cached
        time_filter = f"settb=expr={geometry['fps_den']}/{geometry['fps_num']},setpts=N"
        graph = (f"[0:v]{time_filter},format=yuv420p[reference];"
                 f"[1:v]scale={probe['width']}:{probe['height']}:flags=bilinear:in_range=pc:out_range=tv:out_color_matrix={inverse_matrix},format=yuv420p,setparams=colorspace=bt709:color_trc=bt709:color_primaries=bt709,{time_filter}[distorted];"
                 "[distorted][reference]libvmaf=log_fmt=json:log_path=vmaf_frames.json:model=version=vmaf_v0.6.1:"
                 "feature=name=float_ssim:n_threads=4:n_subsample=1:shortest=1:repeatlast=0")
        command = ["ffmpeg", "-hide_banner", "-nostats", "-threads", "4", "-i", str(source),
                   "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{geometry['width']}x{geometry['height']}",
                   "-framerate", f"{geometry['fps_num']}/{geometry['fps_den']}", "-i", "pipe:0",
                   "-filter_complex_threads", "1", "-filter_complex", graph,
                   "-an", "-fps_mode", "passthrough", "-f", "null", "-"]
        digest = hashlib.sha256()
        with (folder / "perceptual_encoder.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            capture = reader.open_capture()
            try:
                for index in range(geometry["frames"]):
                    ok, bgr = capture.read()
                    if not ok:
                        raise ValueError("Reconstruction ended before declared frame count")
                    rgb = reader.reconstruct(index, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    data = rgb.tobytes()
                    digest.update(data)
                    process.stdin.write(data)
                if capture.read()[0]:
                    raise ValueError("Reconstruction contains extra frames")
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError("Perceptual metric process failed; inspect saved log")
            except BaseException:
                process.kill()
                process.wait()
                raise
            finally:
                capture.release()
                if not process.stdin.closed:
                    process.stdin.close()
    measured = json.loads((folder / "vmaf_frames.json").read_text())
    frames = measured["frames"]
    if len(frames) != geometry["frames"] or [frame["frameNum"] for frame in frames] != list(range(geometry["frames"])):
        raise ValueError("Metric must evaluate every aligned reconstructed frame exactly once")
    vmaf = [frame["metrics"]["vmaf"] for frame in frames]
    ssim = [frame["metrics"]["float_ssim"] for frame in frames]
    result = {"config": config, "command": command, "reconstructed_rgb_sha256": digest.hexdigest(),
              "frame_log_sha256": file_hash(folder / "vmaf_frames.json"), "libvmaf_version": measured.get("version"),
              "ffmpeg_version": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
              "vmaf_mean": float(np.mean(vmaf)), "vmaf_p5": float(np.percentile(vmaf, 5)), "vmaf_min": float(np.min(vmaf)),
              "float_ssim_mean": float(np.mean(ssim)), "float_ssim_min": float(np.min(ssim)),
              "limitations": ["Metric prediction, not subjective equivalence", "RGB conversion differs from earlier base-MP4-only metrics; compare within this protocol",
                              f"Inverse {inverse_matrix} RGB conversion involves clipping/rounding; not direct base-YUV measurement",
                              "No HDR, text-readability or flicker certification"]}
    save_json(path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("runs/native_corrections_2026_10_02/report.json"))
    args = parser.parse_args()
    cv2.setNumThreads(4)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if not report["complete"]:
        raise ValueError("Finish the native correction batch before timing-independent perceptual evaluation")
    results = []
    for row in report["results"]:
        if row["status"] == "evaluated_bt709_reference":
            archive, source = Path(row["archive"]), Path(row["source"])
            if file_hash(archive) != row["archive_sha256"]:
                raise ValueError("Audited BT.709 archive changed")
            print(f"BT.709 reconstruction VMAF: {source.name}", flush=True)
            result = measure(archive, source, archive.parent / "perceptual")
            results.append({"source": row["source"], "method": "av1_bt709", **result})
            print(f"VMAF={result['vmaf_mean']:.4f}, SSIM={result['float_ssim_mean']:.6f}", flush=True)
            continue
        if row["status"] != "evaluated":
            continue
        for method, key in (("av1_native", "control_report"), ("sparse_native", "sparse_report")):
            audit_path = Path(row[key])
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            archive = Path(audit["archive"])
            if file_hash(archive) != audit["archive_sha256"]:
                raise ValueError("Audited archive changed")
            print(f"Actual reconstruction VMAF: {Path(row['source']).name}/{method}", flush=True)
            result = measure(archive, Path(row["source"]), audit_path.parent / "perceptual_compatibility_rgb")
            results.append({"source": row["source"], "method": method, **result})
            print(f"VMAF={result['vmaf_mean']:.4f}, SSIM={result['float_ssim_mean']:.6f}", flush=True)
    save_json(args.report.with_name("perceptual_summary.json"), {"results": results, "complete": True})
