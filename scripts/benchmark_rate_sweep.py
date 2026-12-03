"""Native SDR AV1/HEVC rate curves with complete bytes and exact copied AAC.

Frozen four-point development experiment. Existing version-3 30% AV1 controls
can be reused with hashes and actual underfill reported. No neural claim.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import av
import cv2
import numpy as np
from scripts.benchmark_matched_size import CODECS, fit_control, save_json
from scripts.benchmark_project_dataset import check_timing
from scripts.experiment_sparse_residual import audit
from scripts.measure_archive_perceptual import measure
from scripts.verify_hybrid_mvp import audio_hash, file_hash
from src.hybrid.media_capture import BT709_RGB
from src.hybrid.sparse_residual import RECORD, SparseReader, encode_records, pack_sparse


def verify_saved(saved, destination, expected):
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(f"Saved rate point changed: {key}")
    archive = Path(saved["archive"])
    if file_hash(archive) != saved["archive_sha256"]:
        raise ValueError("Saved rate archive changed")
    if file_hash(destination / "per_frame.csv") != saved["per_frame_csv_sha256"]:
        raise ValueError("Saved rate frame audit changed")
    metric = saved["perceptual"]
    if file_hash(destination / "perceptual/vmaf_frames.json") != metric["frame_log_sha256"]:
        raise ValueError("Saved rate perceptual audit changed")
    if archive.stat().st_size != saved["bytes"] or saved["bytes"] > expected["target_bytes"]:
        raise ValueError("Saved rate archive byte accounting changed")


def run(args):
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.inventory.read_text(encoding="utf-8"))
    config = {"schema": 1, "date": "2026-10-09", "inventory_sha256": file_hash(args.inventory),
              "runner_sha256": file_hash(Path(__file__)),
              "encoder_script_sha256": file_hash(Path(__file__).with_name("benchmark_matched_size.py")),
              "ffmpeg_version": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
              "pyav_version": av.__version__,
              "reuse_report_sha256": file_hash(args.reuse_report), "ratios": args.ratios, "codecs": args.codecs,
              "clips": args.clips, "geometry": "native", "rgb_contract": BT709_RGB,
              "encoder_args": {key: CODECS[key] for key in args.codecs}, "encoder_threads": 4,
              "fit_tolerance": .01, "wrapper_reserve_bytes": 1024, "maximum_complete_underfill": .02,
              "quality": "all frames; pooled native gamma-encoded BT.709 RGB PSNR; reconstructed RGB VMAF v0.6.1 and float SSIM",
              "audio": "copied source AAC; exact decoded float32 samples", "reuse": "verified 30% AV1 point within 2% target underfill"}
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Frozen rate-sweep settings changed; use a new output directory")
    save_json(config_path, config)
    old = json.loads(args.reuse_report.read_text(encoding="utf-8"))
    if not old["complete"]:
        raise ValueError("Reusable color audit is incomplete")
    reusable = {Path(row["source"]).stem: row for row in old["results"] if row["status"] == "evaluated_bt709_reference"}
    results = []
    for row in rows:
        source = (args.sources / row["file"]).resolve()
        if args.clips and source.stem not in args.clips:
            continue
        if file_hash(source) != row["sha256"]:
            raise ValueError("Source differs from frozen inventory")
        video = row["video"]
        unsupported = (video["pix_fmt"] != "yuv420p" or video.get("color_space") != "bt709"
                       or video.get("color_transfer") != "bt709" or video.get("color_primaries") != "bt709"
                       or row["ffprobe"]["streams"][0].get("color_range") != "tv")
        audio = None
        if not unsupported:
            check_timing(source, row)
            clip_folder = folder / source.stem
            clip_folder.mkdir(exist_ok=True)
            audio_path = clip_folder / "source_audio.m4a"
            if not audio_path.exists():
                subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(source), "-map", "0:a:0", "-vn", "-c:a", "copy", str(audio_path)], check=True)
            if audio_hash(audio_path) != audio_hash(source):
                raise ValueError("Remuxed audio differs from source samples")
            audio = audio_path.read_bytes()
        fps = Fraction(video["avg_frame_rate"])
        geometry = {"width": video["width"], "height": video["height"], "frames": int(video["nb_read_frames"]),
                    "fps_num": fps.numerator, "fps_den": fps.denominator}
        for ratio in args.ratios:
            for codec in args.codecs:
                common = {"source": str(source), "source_sha256": row["sha256"], "source_bytes": row["bytes"],
                          "target_ratio": ratio, "target_bytes": math.floor(row["bytes"] * ratio), "codec": codec,
                          "geometry": geometry, "rgb_contract": BT709_RGB}
                if unsupported:
                    result = {**common, "status": "unsupported_color_or_pixel_format", "reason": "Keep source intact; experiment requires tagged limited-range 8-bit SDR BT.709"}
                elif len(audio) >= common["target_bytes"]:
                    result = {**common, "status": "infeasible_copied_audio_budget", "copied_audio_bytes": len(audio),
                              "reason": "Copied AAC representation alone consumes the entire archive allowance"}
                elif len(audio) + 3024 >= common["target_bytes"]:
                    result = {**common, "status": "insufficient_budget_for_fit", "copied_audio_bytes": len(audio),
                              "reason": "Requested fitting path reserves wrapper and container bytes; not a universal impossibility claim"}
                else:
                    destination = clip_folder / f"{round(ratio * 100):02d}pct" / codec
                    destination.mkdir(parents=True, exist_ok=True)
                    report_path = destination / "report.json"
                    if report_path.exists():
                        result = json.loads(report_path.read_text(encoding="utf-8"))
                        verify_saved(result, destination, common)
                        print(f"Reusing audited rate point {source.stem}/{ratio:.0%}/{codec}", flush=True)
                    else:
                        print(f"RATE {source.name} {codec} {ratio:.0%}: {common['target_bytes']:,} complete bytes", flush=True)
                        started = time.perf_counter()
                        archive = destination / f"{source.stem}_{codec}_bt709.neura"
                        fit = None
                        reused = None
                        if ratio == .30 and codec == "av1" and source.stem in reusable:
                            candidate = reusable[source.stem]
                            if file_hash(Path(candidate["archive"])) != candidate["archive_sha256"]:
                                raise ValueError("Reusable AV1 archive changed")
                            if 0 <= common["target_bytes"] - candidate["bytes"] <= common["target_bytes"] * .02:
                                reused = candidate
                        try:
                            if reused is not None:
                                archive = Path(reused["archive"])
                            else:
                                fit = fit_control(source, destination, geometry, codec, audio, row["sha256"],
                                                  common["target_bytes"] - 1024, .01, 12, 4,
                                                  audio_format="aac", color_contract=BT709_RGB)
                                if not archive.exists():
                                    pack_sparse(archive, Path(fit["video_path"]).read_bytes(), audio,
                                                encode_records(np.empty(0, dtype=RECORD)), geometry, row["sha256"], codec,
                                                audio_format="aac", rgb_contract=BT709_RGB)
                            size = archive.stat().st_size
                            if not 0 <= common["target_bytes"] - size <= common["target_bytes"] * .02:
                                raise ValueError("Complete archive outside frozen ceiling/underfill limit")
                            with SparseReader(archive) as reader:
                                if (reader.manifest["video"] != geometry or reader.manifest["source_sha256"] != row["sha256"]
                                        or reader.rgb_contract != BT709_RGB or len(reader.records)
                                        or reader.archive.read("audio.m4a") != audio):
                                    raise ValueError("Rate archive differs from requested source/geometry/audio/color")
                            measured = audit(archive, source, per_frame_path=destination / "per_frame.csv")
                            perceptual = measure(archive, source, destination / "perceptual")
                            result = {**common, "status": "evaluated", "archive": str(archive), "archive_sha256": file_hash(archive),
                                      "bytes": size, "source_size_ratio": size / row["bytes"], "target_shortfall_bytes": common["target_bytes"] - size,
                                      "copied_audio_bytes": len(audio), "control_fit": fit,
                                      "reused_archive_sha256": None if reused is None else reused["archive_sha256"],
                                      "seconds": time.perf_counter() - started, "perceptual": perceptual, **measured}
                            save_json(report_path, result)
                            print(f"RESULT {source.stem}/{ratio:.0%}/{codec}: {size:,} bytes, PSNR={measured['quality']['base_native']['global_rgb_psnr_db']:.3f}, VMAF={perceptual['vmaf_mean']:.3f}", flush=True)
                        except (RuntimeError, subprocess.CalledProcessError, ValueError) as exc:
                            result = {**common, "status": "failed", "error": str(exc)}
                            save_json(destination / "failure.json", result)
                            print(f"FAILED {source.stem}/{ratio:.0%}/{codec}: {exc}", flush=True)
                results.append(result)
                save_json(folder / "report.json", {"config": config, "results": results, "complete": False})
    save_json(folder / "report.json", {"config": config, "results": results, "complete": True,
              "environment": {"python": platform.python_version(), "platform": platform.platform(), "pyav": av.__version__,
                              "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]},
              "limitations": ["Development clips, not held-out tests", "Conventional controls only; neural codec reproduction remains separate",
                              "Same requested ceilings, actual achieved sizes differ by up to the declared 2% underfill; use actual bytes for curves",
                              "Source-relative ratios depend on YouTube acquisition encoding", "RGB-path metrics are not direct YUV metrics or subjective equivalence",
                              "No HDR or end-to-end player performance claim"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("runs/project_dataset_2026_10_02/inventory.json"))
    parser.add_argument("--sources", type=Path, default=Path("project dataset videos"))
    parser.add_argument("--reuse-report", type=Path, default=Path("runs/bt709_references_2026_10_02/report.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/rate_sweep_2026_10_09"))
    parser.add_argument("--ratios", type=float, nargs="+", default=[.15, .20, .25, .30])
    parser.add_argument("--codecs", choices=["av1", "hevc"], nargs="+", default=["av1", "hevc"])
    parser.add_argument("--clips", nargs="*")
    args = parser.parse_args()
    if (len(set(args.ratios)) != len(args.ratios) or any(r not in (.15, .20, .25, .30) for r in args.ratios)
            or len(set(args.codecs)) != len(args.codecs)):
        raise ValueError("Use unique frozen ratio/codec settings")
    cv2.setNumThreads(4)
    run(args)
