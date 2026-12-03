"""Full-frame VMAF and float-SSIM for audited conventional dataset controls.

Metrics use FFmpeg planar YUV conversion/enlargement rather than OpenCV RGB.
They complement, but do not replace, viewing and native RGB error measurements.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.verify_hybrid_mvp import file_hash
from scripts.benchmark_matched_size import save_json


def measure(row, folder):
    source, video = Path(row["source"]), Path(row["control_fit"]["video_path"])
    if file_hash(source) != row["source_sha256"] or file_hash(video) != row["control_fit"]["video_sha256"]:
        raise ValueError("Metric input differs from the full-frame audit")
    geometry = row["geometry"]
    config = {"source_sha256": row["source_sha256"], "video_sha256": row["control_fit"]["video_sha256"],
              "frames": row["frames"], "native": [row["native_width"], row["native_height"]], "model": "vmaf_v0.6.1",
              "timing": "same rational frame-index timebase; setpts=N", "scaler": "FFmpeg bilinear", "format": "yuv420p",
              "vmaf_threads": 4, "subsampling": 1}
    path = folder / "perceptual_metrics.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["config"] != config or file_hash(folder / "vmaf_frames.json") != saved["frame_log_sha256"]:
            raise ValueError("Cached perceptual result has changed")
        return saved
    time_filter = f"settb=expr={geometry['fps_den']}/{geometry['fps_num']},setpts=N"
    graph = (f"[0:v]{time_filter},format=yuv420p[reference];"
             f"[1:v]scale={row['native_width']}:{row['native_height']}:flags=bilinear,{time_filter},format=yuv420p[distorted];"
             "[distorted][reference]libvmaf=log_fmt=json:log_path=vmaf_frames.json:model=version=vmaf_v0.6.1:"
             "feature=name=float_ssim:n_threads=4:n_subsample=1:shortest=1:repeatlast=0")
    command = ["ffmpeg", "-hide_banner", "-nostats", "-threads", "4", "-i", str(source), "-threads", "4", "-i", str(video),
               "-filter_complex_threads", "1", "-filter_complex", graph, "-an", "-fps_mode", "passthrough", "-f", "null", "-"]
    with (folder / "perceptual_encoder.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=folder, stdout=subprocess.DEVNULL, stderr=log, check=True)
    measured = json.loads((folder / "vmaf_frames.json").read_text())
    frames = measured["frames"]
    if len(frames) != row["frames"] or [frame["frameNum"] for frame in frames] != list(range(row["frames"])):
        raise ValueError("VMAF did not evaluate every aligned frame exactly once")
    vmaf = [frame["metrics"]["vmaf"] for frame in frames]
    ssim = [frame["metrics"]["float_ssim"] for frame in frames]
    result = {"config": config, "command": command, "libvmaf_version": measured.get("version"),
              "ffmpeg_version": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
              "frame_log_sha256": file_hash(folder / "vmaf_frames.json"),
              "vmaf_mean": float(np.mean(vmaf)), "vmaf_p5": float(np.percentile(vmaf, 5)), "vmaf_min": float(np.min(vmaf)),
              "float_ssim_mean": float(np.mean(ssim)), "float_ssim_min": float(np.min(ssim)),
              "limitations": ["Metric prediction, not subjective equivalence", "Planar YUV/FFmpeg scaling differs from OpenCV RGB PSNR path",
                              "Compressed local source reference, not pristine camera master", "No HDR, text-readability or temporal-flicker certification"]}
    save_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("runs/project_dataset_h264_540_2026_10_02/report.json"))
    args = parser.parse_args()
    rows = json.loads(args.report.read_text())["results"]
    results = []
    for row in rows:
        if row["status"] != "evaluated_conventional_reference":
            continue
        folder = Path(row["archive"]).parent
        print(f"Full-frame metrics: {Path(row['source']).name}/{row['codec']}", flush=True)
        result = measure(row, folder)
        print(f"VMAF {result['vmaf_mean']:.3f}; float SSIM {result['float_ssim_mean']:.6f}", flush=True)
        results.append({"source": row["source"], "codec": row["codec"], **result})
    save_json(args.report.with_name("perceptual_summary.json"), {"results": results})


if __name__ == "__main__":
    main()
