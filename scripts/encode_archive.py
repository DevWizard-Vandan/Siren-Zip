"""Encode a native SDR AV1 reference, audit it, and keep the original source intact.

This is a conventional baseline workflow. A passed numerical policy recommends
viewing review; it does not establish perceptual equivalence or a neural gain.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from scripts.audit_archive import run as audit_archive, source_facts
from scripts.benchmark_matched_size import CODECS, fit_control, save_json
from scripts.verify_hybrid_mvp import audio_hash, file_hash
from src.hybrid.audio_payload import audio_layout
from src.hybrid.media_capture import BT709_RGB
from src.hybrid.quality_gate import QualityPolicy
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse


def preflight(source):
    facts = source_facts(source)
    if not facts["track_layout_supported"]:
        raise ValueError("Unsupported tracks, aspect ratio or rotation; keep the original")
    if not facts["timing_supported"]:
        raise ValueError("Unsupported stream start times or variable video timing; keep the original")
    g = facts["video"]
    if not (0 < g["width"] <= 4096 and 0 < g["height"] <= 2160 and g["frames"] <= 1_000_000
            and g["width"] % 2 == 0 and g["height"] % 2 == 0):
        raise ValueError("Source geometry exceeds the supported even-dimension SDR profile")
    return facts


def run(source, destination, policy, threads=4, attempts=6):
    source, destination = source.resolve(), destination.resolve()
    if not source.is_file() or source.is_relative_to(destination):
        raise ValueError("Provide an existing source outside the output folder")
    if not 1 <= threads <= 32 or not 1 <= attempts <= 12:
        raise ValueError("Threads must be 1..32 and attempts 1..12")
    facts = preflight(source)
    destination.mkdir(parents=True, exist_ok=True)
    config = {"source": facts, "policy": asdict(policy), "encoder_args": CODECS["av1"],
              "encoder_threads": threads, "attempts": attempts,
              "runner_sha256": file_hash(Path(__file__)),
              "encoder_script_sha256": file_hash(Path(__file__).with_name("benchmark_matched_size.py")),
              "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]}
    config_path = destination / "encode_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output folder contains a different source, policy or encoder; choose a fresh folder")
    if not config_path.exists() and any(destination.iterdir()):
        raise ValueError("Choose an empty output folder for a new encoding job")
    save_json(config_path, config)
    audio_format = "none" if facts["audio_tracks"] == 0 else {"aac-m4a-copy": "aac", "opus-ogg-copy": "opus"}[facts["archive_audio_codec"]]
    audio_name, _ = audio_layout(audio_format)
    audio = b""
    if audio_name is not None:
        audio_path = destination / audio_name
        if not audio_path.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(source), "-map", "0:a:0",
                            "-vn", "-c:a", "copy", str(audio_path)], check=True)
        if audio_hash(audio_path) != audio_hash(source):
            raise ValueError("Copied audio samples differ from the source")
        audio = audio_path.read_bytes()
    ceiling = math.floor(facts["bytes"] * policy.max_source_ratio)
    if len(audio) + 3024 >= ceiling:
        result = {"complete": True, "status": "infeasible_copied_audio_budget", "source_modified": False,
                  "byte_ceiling": ceiling, "copied_audio_bytes": len(audio), "action": "keep original source"}
        save_json(destination / "result.json", result)
        return result
    print(f"Encoding native {facts['video']['width']}x{facts['video']['height']} AV1; complete ceiling {ceiling:,} bytes", flush=True)
    fit = fit_control(source, destination / "fit", facts["video"], "av1", audio, facts["sha256"],
                      ceiling - 1024, .01, attempts, threads, audio_format=audio_format, color_contract=BT709_RGB)
    if file_hash(source) != facts["sha256"]:
        raise ValueError("Source changed during encoding")
    archive = destination / "candidate.neura"
    timeline = facts["timeline"]
    video_start = Fraction(timeline["video_start_num"], timeline["video_start_den"])
    if not archive.exists():
        pack_sparse(archive, Path(fit["video_path"]).read_bytes(), audio, encode_records(np.empty(0, dtype=RECORD)),
                    facts["video"], facts["sha256"], "av1", audio_format=audio_format, rgb_contract=BT709_RGB,
                    video_start=video_start)
    measured = audit_archive(source, archive, destination / "quality", policy)
    passed = measured["decision"]["meets_numeric_screen"]
    result = {"complete": True, "status": "candidate_for_viewing_review" if passed else "quality_screen_failed",
              "source_modified": False, "archive": str(archive), "archive_sha256": measured["archive_sha256"],
              "archive_bytes": measured["archive_bytes"], "source_bytes": facts["bytes"],
              "source_size_ratio": measured["archive_bytes"] / facts["bytes"],
              "decision": measured["decision"], "audit_report": str(destination / "quality/report.json"),
              "action": measured["action"], "encoder": "conventional AV1, no neural correction"}
    save_json(destination / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-source-ratio", type=float, default=.30)
    parser.add_argument("--min-rgb-psnr", type=float, default=40.0)
    parser.add_argument("--min-vmaf", type=float, default=95.0)
    parser.add_argument("--min-p5-vmaf", type=float, default=90.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=6)
    args = parser.parse_args()
    try:
        result = run(args.source, args.output_dir,
                     QualityPolicy(args.max_source_ratio, args.min_rgb_psnr, args.min_vmaf, args.min_p5_vmaf),
                     args.threads, args.attempts)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Encoding stopped; keep original: {error}\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "candidate_for_viewing_review" else 2)


if __name__ == "__main__":
    main()
