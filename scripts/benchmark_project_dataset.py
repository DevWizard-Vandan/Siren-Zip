"""Full-frame SDR controls with copied AAC and actual cold-storage accounting.

These conventional references establish a baseline. They are not claimed as a
new codec. Unsupported sources and infeasible copied-audio budgets are retained
as explicit outcomes, never silently converted or excluded from the report.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.benchmark_matched_size import fit_control, save_json
from scripts.verify_hybrid_mvp import audio_hash, file_hash, psnr
from src.hybrid.sparse_residual import RECORD, SparseReader, encode_records, pack_sparse


def evaluate(source_path, archive_path, folder):
    rows, total_error, values = [], 0.0, 0
    with SparseReader(archive_path) as reader:
        if reader.audio_path is None:
            streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(source_path)], text=True))["streams"]
            if any(stream["codec_type"] == "audio" for stream in streams):
                raise ValueError("Video-only archive would drop source audio")
            actual_audio = expected_audio = None
        else:
            actual_audio, expected_audio = audio_hash(reader.audio_path), audio_hash(source_path)
        if actual_audio != expected_audio:
            raise ValueError("Archived AAC samples differ from source")
        source, decoded = cv2.VideoCapture(str(source_path)), reader.open_capture()
        frames = reader.manifest["video"]["frames"]
        try:
            for index in range(frames):
                a, native = source.read()
                b, base = decoded.read()
                if not a or not b:
                    raise ValueError(f"Media ended before frame {index}")
                native = cv2.cvtColor(native, cv2.COLOR_BGR2RGB)
                base = cv2.cvtColor(base, cv2.COLOR_BGR2RGB)
                reconstructed = cv2.resize(base, (native.shape[1], native.shape[0]), interpolation=cv2.INTER_LINEAR)
                error = cv2.norm(native, reconstructed, cv2.NORM_L2SQR)
                total_error += error
                values += native.size
                rows.append({"frame": index, "native_rgb_sse": error, "native_rgb_psnr_db": psnr(error, native.size)})
            if source.read()[0] or decoded.read()[0]:
                raise ValueError("Media contains extra frames")
        finally:
            source.release(); decoded.release()
    with (folder / "per_frame.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    scores = [row["native_rgb_psnr_db"] for row in rows]
    return {"frames": len(rows), "global_native_rgb_psnr_db": psnr(total_error, values),
            "mean_native_frame_rgb_psnr_db": float(np.mean(scores)), "worst_native_frame_rgb_psnr_db": float(np.min(scores)),
            "audio_float32_sha256": None if actual_audio is None else actual_audio[0],
            "audio_pcm_bytes": None if actual_audio is None else actual_audio[1],
            "audio_identical": None if actual_audio is None else True,
            "audio_status": "not applicable; source has no audio" if actual_audio is None else "decoded samples identical",
            "per_frame_csv_sha256": file_hash(folder / "per_frame.csv")}


def check_timing(source, row, start=0):
    output = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
                                      "-show_entries", "packet=pts_time", "-of", "json", str(source)], text=True)
    packets = json.loads(output)["packets"]
    points = np.sort([float(packet["pts_time"]) for packet in packets])
    fps = Fraction(row["video"]["avg_frame_rate"])
    if not len(points) or len(points) != int(row["video"]["nb_read_frames"]) or abs(points[0] - float(start)) > 1e-4:
        raise ValueError("Source packet/frame count or first timestamp is unsupported")
    if len(points) > 1 and np.max(np.abs(np.diff(points) - 1 / float(fps))) > 1e-4:
        raise ValueError("Source timestamps are not supported constant frame rate")


def run(args):
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    config = {"inventory_sha256": file_hash(args.inventory), "ratio": args.ratio, "width": args.width,
              "height": args.height, "codecs": args.codecs, "clips": args.clips, "tolerance": args.tolerance,
              "threads": args.threads, "schema": 1}
    path = folder / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Output directory contains a different experiment")
    save_json(path, config)
    results = []
    for row in json.loads(args.inventory.read_text(encoding="utf-8")):
        if args.clips and Path(row["file"]).stem not in args.clips:
            continue
        source = (args.sources / row["file"]).resolve()
        if file_hash(source) != row["sha256"]:
            raise ValueError("Dataset source differs from frozen inventory")
        video = row["video"]
        common = {"source": str(source), "source_sha256": row["sha256"], "source_bytes": row["bytes"],
                  "target_bytes": math.floor(row["bytes"] * args.ratio), "native_width": video["width"], "native_height": video["height"]}
        if video["pix_fmt"] != "yuv420p" or video.get("color_transfer") in ("smpte2084", "arib-std-b67"):
            results.append({**common, "status": "unsupported_hdr_or_pixel_format", "reason": "Keep HDR/10-bit source intact; this experiment is 8-bit SDR only"})
            continue
        if len(row["audio"]) != 1 or row["audio"][0]["codec_name"] != "aac" or row["audio"][0]["channels"] != 2:
            results.append({**common, "status": "unsupported_audio"}); continue
        if abs(float(row["audio"][0].get("start_time") or 0)) > .001:
            results.append({**common, "status": "unsupported_audio_timing", "reason": "Nonzero source audio offset is not represented by this profile"}); continue
        if video["width"] * args.height != video["height"] * args.width:
            results.append({**common, "status": "unsupported_aspect_ratio", "reason": "Working geometry must retain source aspect ratio"}); continue
        check_timing(source, row)
        clip_folder = folder / source.stem
        clip_folder.mkdir(exist_ok=True)
        audio_path = clip_folder / "source_audio.m4a"
        if not audio_path.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(source), "-map", "0:a:0", "-vn", "-c:a", "copy", str(audio_path)], check=True)
        if audio_hash(audio_path) != audio_hash(source):
            raise ValueError("AAC remux changed decoded source samples")
        audio = audio_path.read_bytes()
        if len(audio) + 2_000 >= common["target_bytes"]:
            results.append({**common, "status": "infeasible_copied_audio_budget", "copied_audio_bytes": len(audio),
                            "reason": "Copied AAC representation alone exceeds this profile's total target; not a universal information-theoretic impossibility"})
            continue
        fps = Fraction(video["avg_frame_rate"])
        geometry = {"width": args.width, "height": args.height, "fps_num": fps.numerator, "fps_den": fps.denominator,
                    "frames": int(video["nb_read_frames"])}
        for codec in args.codecs:
            destination = clip_folder / codec
            destination.mkdir(exist_ok=True)
            final_report = destination / "report.json"
            if final_report.exists():
                saved = json.loads(final_report.read_text())
                if file_hash(Path(saved["archive"])) != saved["archive_sha256"] or file_hash(destination / "per_frame.csv") != saved["per_frame_csv_sha256"]:
                    raise ValueError("Saved evaluation has changed")
                results.append(saved); print(f"Reusing audited {source.stem}/{codec}", flush=True); continue
            print(f"Starting {source.name}/{codec}: complete ceiling {common['target_bytes']:,} bytes", flush=True)
            started = time.perf_counter()
            try:
                # Charge an additional 400 bytes for the player's zero-residual
                # wrapper rather than allowing wrapper overhead past the target.
                control = fit_control(source, destination, geometry, codec, audio, row["sha256"],
                                      common["target_bytes"] - 400, args.tolerance, 8, args.threads, audio_format="aac")
                archive = destination / f"{source.stem}_{codec}.neura"
                if not archive.exists():
                    pack_sparse(archive, Path(control["video_path"]).read_bytes(), audio,
                                encode_records(np.empty(0, dtype=RECORD)), geometry, row["sha256"], codec, audio_format="aac")
                if archive.stat().st_size > common["target_bytes"]:
                    raise ValueError("Playable archive exceeds complete byte ceiling")
                measured = evaluate(source, archive, destination)
                result = {**common, "status": "evaluated_conventional_reference", "codec": codec, "geometry": geometry,
                          "archive": str(archive), "archive_sha256": file_hash(archive), "bytes": archive.stat().st_size,
                          "source_size_ratio": archive.stat().st_size / row["bytes"], "control_fit": control,
                          "seconds": time.perf_counter() - started, **measured}
                save_json(final_report, result)
                print(f"{source.stem}/{codec}: {result['source_size_ratio']:.2%}, native PSNR {result['global_native_rgb_psnr_db']:.3f} dB", flush=True)
            except (RuntimeError, subprocess.CalledProcessError, ValueError) as exc:
                result = {**common, "codec": codec, "status": "failed", "error": str(exc)}
                print(f"Recorded failure: {source.stem}/{codec}: {exc}", flush=True)
            results.append(result)
            save_json(folder / "report.json", {"config": config, "results": results, "complete": False})
    save_json(folder / "report.json", {"config": config, "results": results, "complete": True,
                 "environment": {"python": platform.python_version(), "opencv": cv2.__version__, "platform": platform.platform()},
                 "limitations": ["Conventional references only; no neural advantage claim", "YouTube-derived compressed sources; acquisition/cut recipe affects denominators",
                                  "One achieved rate per source; no perceptual or HDR validation", "Audio-too-large and unsupported inputs retained explicitly"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("runs/project_dataset_2026_10_02/inventory.json"))
    parser.add_argument("--sources", type=Path, default=Path("project dataset videos"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/project_dataset_h264_540_2026_10_02"))
    parser.add_argument("--codecs", nargs="+", choices=["h264", "hevc", "av1"], default=["h264"])
    parser.add_argument("--clips", nargs="*")
    parser.add_argument("--ratio", type=float, default=.30)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=.01)
    args = parser.parse_args()
    if not 0 < args.ratio < 1 or not 0 < args.tolerance <= .02 or args.width < 2 or args.height < 2 or args.width % 2 or args.height % 2 or args.threads < 1:
        raise ValueError("Invalid experiment bounds")
    run(args)


if __name__ == "__main__":
    main()
