"""Independently audit an existing native SDR reference archive without replacing its source."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
from scripts.benchmark_matched_size import save_json
from scripts.benchmark_project_dataset import check_timing
from scripts.experiment_fitted_filter import decode_without_source
from scripts.experiment_sparse_residual import audit
from scripts.measure_archive_perceptual import measure
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.media_capture import BT709_RGB
from src.hybrid.quality_gate import QualityPolicy, evaluate_quality
from src.hybrid.sparse_residual import SparseReader
from src.hybrid.timeline import timeline_fields


def stream_start(stream):
    if "start_pts" not in stream or "time_base" not in stream:
        return None
    return int(stream["start_pts"]) * Fraction(stream["time_base"])


def source_facts(path):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)], text=True))
    streams = probe["streams"]
    videos = [s for s in streams if s["codec_type"] == "video"]
    audio = [s for s in streams if s["codec_type"] == "audio"]
    if len(videos) != 1:
        raise ValueError("Exactly one video stream is supported")
    v = videos[0]
    if v.get("pix_fmt") != "yuv420p" or v.get("color_range") != "tv" or any(
            v.get(k) != "bt709" for k in ("color_space", "color_primaries", "color_transfer")):
        raise ValueError("Source requires explicitly tagged limited-range 8-bit BT.709 SDR")
    fps = Fraction(v["avg_frame_rate"])
    frames = int(v["nb_read_frames"])
    if fps <= 0 or frames <= 0:
        raise ValueError("Source has no positive constant frame rate/count")
    starts = [stream_start(s) for s in [v, *audio]]
    offset = starts[0]
    timing = offset is not None and all(t == 0 for t in starts[1:])
    timeline = None
    if timing:
        try:
            timeline = timeline_fields(offset)
            check_timing(path, {"video": v}, start=offset)
        except ValueError:
            timing = False
    geometry = {"width": v["width"], "height": v["height"], "frames": frames,
                "fps_num": fps.numerator, "fps_den": fps.denominator}
    rotations = [s for s in v.get("side_data_list", []) if s.get("rotation", 0) != 0]
    audio_codec = {"aac": "aac-m4a-copy", "opus": "opus-ogg-copy"}.get(audio[0]["codec_name"]) if len(audio) == 1 else "none"
    return {"path": str(path), "sha256": file_hash(path), "bytes": path.stat().st_size,
            "video": geometry, "audio_tracks": len(audio), "archive_audio_codec": audio_codec,
            "timing_supported": timing, "timeline": timeline,
            "stream_start_times": [None if t is None else float(t) for t in starts],
            "track_layout_supported": len(streams) == 1 + len(audio) and len(audio) <= 1
                and (not audio or audio_codec is not None) and not rotations
                and v.get("sample_aspect_ratio", "1:1") == "1:1",
            "source_video_codec": v["codec_name"]}


def run(source, archive, destination, policy):
    source, archive, destination = source.resolve(), archive.resolve(), destination.resolve()
    if source == archive or not source.is_file() or not archive.is_file():
        raise ValueError("Provide separate existing source and archive files")
    generated = [destination / name for name in ("screen_config.json", "per_frame.csv", "report.json")]
    if any(path.resolve() in (source, archive) for path in generated) or source.is_relative_to(destination / "perceptual") or archive.is_relative_to(destination / "perceptual"):
        raise ValueError("Output evidence paths must not overwrite an input")
    destination.mkdir(parents=True, exist_ok=True)
    facts = source_facts(source)
    digest = file_hash(archive)
    config = {"source": facts, "archive_sha256": digest, "policy": asdict(policy),
              "runner_sha256": file_hash(Path(__file__)),
              "gate_sha256": file_hash(Path(__file__).resolve().parent.parent / "src/hybrid/quality_gate.py")}
    config_path = destination / "screen_config.json"
    if not config_path.exists() and any(destination.iterdir()):
        raise ValueError("Choose an empty output folder for a new audit")
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output folder belongs to a different source/archive/policy; choose a fresh folder")
    save_json(config_path, config)
    with SparseReader(archive) as reader:
        if reader.rgb_contract != BT709_RGB or reader.manifest["source_sha256"] != facts["sha256"]:
            raise ValueError("Archive must declare BT.709 and identify the exact source")
        manifest = reader.manifest
        audio_start = None
        if reader.audio_path is not None:
            audio_streams = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(reader.audio_path)], text=True))["streams"]
            if len(audio_streams) == 1:
                position = stream_start(audio_streams[0])
                audio_start = str(position) if position is not None else None
    cv2.setNumThreads(4)
    print("Comparing every decoded frame and exact source audio...", flush=True)
    frame_audit = audit(archive, source, per_frame_path=destination / "per_frame.csv")
    frame_audit["archive_audio_start"] = audio_start
    print("Measuring every reconstructed frame...", flush=True)
    perceptual = measure(archive, source, destination / "perceptual")
    independent = decode_without_source(archive)
    if file_hash(source) != facts["sha256"] or file_hash(archive) != digest:
        raise ValueError("Input changed during the audit")
    decision = evaluate_quality(facts, manifest, archive.stat().st_size, digest, frame_audit,
                                perceptual, independent, policy)
    report = {"complete": True, "source": facts, "archive": str(archive), "archive_sha256": digest,
              "archive_bytes": archive.stat().st_size, "audit": frame_audit,
              "perceptual": perceptual, "independent_rgb_sha256": independent, "decision": decision,
              "action": "candidate for viewing review" if decision["meets_numeric_screen"] else "keep original source; candidate did not pass screen",
              "source_modified": False}
    save_json(destination / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-source-ratio", type=float, default=.30)
    parser.add_argument("--min-rgb-psnr", type=float, default=40.0)
    parser.add_argument("--min-vmaf", type=float, default=95.0)
    parser.add_argument("--min-p5-vmaf", type=float, default=90.0)
    args = parser.parse_args()
    try:
        policy = QualityPolicy(args.max_source_ratio, args.min_rgb_psnr, args.min_vmaf, args.min_p5_vmaf)
        report = run(args.source, args.archive, args.output_dir, policy)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Audit failed: {error}\n")
    print(json.dumps(report["decision"], indent=2))
    raise SystemExit(0 if report["decision"]["meets_numeric_screen"] else 2)


if __name__ == "__main__":
    main()
