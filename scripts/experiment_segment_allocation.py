"""Compare fixed and quality-prioritized native AV1 segment allocations."""
from __future__ import annotations

import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
from scripts.audit_archive import source_facts
from scripts.benchmark_matched_size import save_json
from scripts.experiment_fitted_filter import decode_without_source
from scripts.experiment_sparse_residual import audit
from scripts.measure_archive_perceptual import measure
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.media_capture import BT709_RGB
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse


LEVELS = tuple(range(20, 57, 6))
FRAMING_RESERVE = 4096


def select_allocations(groups, video_allowance):
    """Compare shared CQ and max-min over the same measured candidate grid."""
    uniform = adaptive = None
    uniform_score = adaptive_score = None
    for selection in itertools.product(*groups):
        size = sum(row["bytes"] for row in selection)
        if size > video_allowance:
            continue
        quality = [row["vmaf"] for row in selection]
        frames = sum(row["frames"] for row in selection)
        average = sum(row["vmaf"] * row["frames"] for row in selection) / frames
        adaptive_key = (min(quality), average, -size)
        if adaptive is None or adaptive_key > adaptive_score:
            adaptive, adaptive_score = selection, adaptive_key
        if len({row["cq"] for row in selection}) == 1:
            uniform_key = (average, -size)
            if uniform is None or uniform_key > uniform_score:
                uniform, uniform_score = selection, uniform_key
    return uniform, adaptive


def ffmpeg(command, log):
    with log.open("w", encoding="utf-8") as output:
        subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "warning", "-n", *command],
                       stdout=output, stderr=subprocess.STDOUT, check=True)


def encode(reference, output, cq, timescale):
    start = time.perf_counter()
    ffmpeg(["-threads", "4", "-i", str(reference), "-map", "0:v:0", "-an", "-sn", "-dn",
            "-c:v", "av1_nvenc", "-preset", "p7", "-tune", "hq", "-bf", "0", "-rc", "vbr",
            "-cq", str(cq), "-b:v", "0", "-maxrate", "0", "-bufsize", "0", "-pix_fmt", "yuv420p",
            "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-fps_mode", "passthrough", "-video_track_timescale", str(timescale), str(output)], output.with_suffix(".log"))
    return time.perf_counter() - start


def candidate_quality(reference, video, folder, fps, frames):
    pts = f"settb={fps.denominator}/{fps.numerator},setpts=N"
    graph = (f"[0:v]{pts}[ref];[1:v]{pts}[dist];"
             "[dist][ref]libvmaf=log_fmt=json:log_path=frames.json:"
             "model=version=vmaf_v0.6.1:n_threads=4:n_subsample=1:shortest=1:repeatlast=0")
    with (folder / "vmaf.log").open("w", encoding="utf-8") as log:
        subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-threads", "4",
                        "-i", str(reference), "-threads", "4", "-i", str(video), "-filter_complex_threads", "1",
                        "-filter_complex", graph, "-an", "-f", "null", "-"], cwd=folder,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = json.loads((folder / "frames.json").read_text())["frames"]
    if [row["frameNum"] for row in rows] != list(range(frames)):
        raise ValueError("Candidate VMAF frame count differs from its source segment")
    return mean(row["metrics"]["vmaf"] for row in rows)


def segment_grid(source, folder, fps, total_frames):
    count = math.ceil(total_frames / (3 * fps))
    if not 1 <= count <= 6:
        raise ValueError("This experiment supports at most six segments per clip")
    boundaries = [round(i * Fraction(total_frames, count)) for i in range(count + 1)]
    groups = []
    for index, (first, last) in enumerate(zip(boundaries, boundaries[1:])):
        work = folder / f"segment_{index:02d}"
        work.mkdir()
        reference = work / "reference.mp4"
        ffmpeg(["-threads", "4", "-i", str(source), "-map", "0:v:0", "-an", "-vf",
                f"trim=start_frame={first}:end_frame={last},setpts=PTS-STARTPTS",
                "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast", "-threads", "4", "-pix_fmt", "yuv420p",
                "-color_range", "tv", "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
                "-fps_mode", "passthrough", "-video_track_timescale", str(fps.numerator), str(reference)], work / "reference.log")
        group = []
        for cq in LEVELS:
            trial = work / f"cq{cq}"
            trial.mkdir()
            video = trial / "video.mp4"
            seconds = encode(reference, video, cq, fps.numerator)
            score = candidate_quality(reference, video, trial, fps, last - first)
            row = {"cq": cq, "video": str(video), "bytes": video.stat().st_size, "vmaf": score,
                   "frames": last - first, "range": [first, last], "encode_seconds": seconds,
                   "video_sha256": file_hash(video), "frame_log_sha256": file_hash(trial / "frames.json")}
            save_json(trial / "result.json", row)
            group.append(row)
        groups.append(group)
        save_json(folder / "segment_grid.json", groups)
        print(f"Segment {index + 1}/{count} scored at all {len(LEVELS)} settings", flush=True)
    return groups


def assemble(selection, folder, fps):
    playlist = folder / "concat.txt"
    lines = []
    for row in selection:
        # Candidate paths are relative to this controlled experiment folder.
        path = Path(row["video"]).as_posix().replace("'", "'\\''")
        lines.extend((f"file '{path}'", f"duration {float(row['frames'] / fps):.9f}"))
    playlist.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = folder / "video.mp4"
    ffmpeg(["-f", "concat", "-safe", "0", "-i", str(playlist), "-map", "0:v:0", "-c:v", "copy",
            "-video_track_timescale", str(fps.numerator), str(output)], folder / "concat.log")
    return output


def evaluate(source, video, folder, facts, audio, ceiling):
    geometry = facts["video"]
    media = source_facts(video)
    if media["video"] != geometry or not media["timing_supported"]:
        raise ValueError("Assembled AV1 frame count, geometry or cadence differs from source")
    fields = facts["timeline"]
    start = Fraction(fields["video_start_num"], fields["video_start_den"])
    archive = folder / "candidate.neura"
    size = pack_sparse(archive, video.read_bytes(), audio, encode_records(np.empty(0, dtype=RECORD)),
                       geometry, facts["sha256"], "av1", audio_format="aac" if audio else "none",
                       rgb_contract=BT709_RGB, video_start=start)
    if size > ceiling:
        raise ValueError(f"Complete archive has {size:,} bytes, above ceiling {ceiling:,}")
    measured = audit(archive, source, per_frame_path=folder / "per_frame.csv")
    perceptual = measure(archive, source, folder / "perceptual")
    digest = decode_without_source(archive)
    if digest != perceptual["reconstructed_rgb_sha256"]:
        raise ValueError("Source-free decode differs from the perceptual audit")
    return {"bytes": size, "within_2pct_of_ceiling": ceiling - size <= ceiling / 50,
            "archive": str(archive), "archive_sha256": file_hash(archive), "frames": measured["frames"],
            "audio_identical": measured["audio_identical"], "rgb_sha256": digest,
            "psnr_db": measured["quality"]["corrected_native"]["global_rgb_psnr_db"],
            "mean_vmaf": perceptual["vmaf_mean"], "p5_vmaf": perceptual["vmaf_p5"],
            "vmaf_log_sha256": perceptual["frame_log_sha256"]}


def run(args):
    source, folder = args.source.resolve(), args.output_dir.resolve()
    facts = source_facts(source)
    if not facts["timing_supported"] or not facts["track_layout_supported"]:
        raise ValueError("The candidate needs a supported CFR source and track layout")
    if bool(facts["audio_tracks"]) != bool(args.aac) or (args.aac and facts["archive_audio_codec"] != "aac-m4a-copy"):
        raise ValueError("Provide the matching copied AAC member for audio-bearing input")
    audio = args.aac.read_bytes() if args.aac else b""
    ceiling = args.ceiling
    allowance = ceiling - len(audio) - FRAMING_RESERVE
    if not 0 < allowance < ceiling < args.original_bytes:
        raise ValueError("Budget must cover copied audio and framing and stay below source bytes")
    folder.mkdir(parents=True, exist_ok=False)
    config = {"source": facts, "ceiling": ceiling, "original_bytes": args.original_bytes,
              "levels": LEVELS, "protocol_sha256": file_hash(Path("docs/research/protocols/SEGMENT_ALLOCATION_PROTOCOL_2026_11_18.md")),
              "runner_sha256": file_hash(Path(__file__))}
    save_json(folder / "config.json", config)
    fps = Fraction(facts["video"]["fps_num"], facts["video"]["fps_den"])
    cv2.setNumThreads(4)
    results = {}
    whole = folder / "whole"
    whole.mkdir()
    trials = []
    for cq in LEVELS:
        video = whole / f"cq{cq}.mp4"
        seconds = encode(source, video, cq, fps.numerator)
        trials.append({"cq": cq, "bytes": video.stat().st_size, "encode_seconds": seconds,
                       "video_sha256": file_hash(video)})
        save_json(whole / "attempts.json", trials)
        if video.stat().st_size <= allowance:
            results["whole"] = {"cq": cq, **evaluate(source, video, whole, facts, audio, ceiling)}
            break
    if not results:
        results["whole"] = {"status": "no fitting whole-clip CQ"}
    save_json(folder / "result.json", {"complete": False, "config": config, "arms": results})
    groups = segment_grid(source, folder, fps, facts["video"]["frames"])
    uniform, adaptive = select_allocations(groups, allowance)
    for name, selection in (("uniform", uniform), ("adaptive", adaptive)):
        if selection is None:
            results[name] = {"status": "no fitting segment allocation"}
            continue
        make = folder / name
        make.mkdir()
        video = assemble(selection, make, fps)
        results[name] = {"segments": selection, **evaluate(source, video, make, facts, audio, ceiling)}
    save_json(folder / "result.json", {"complete": True, "config": config, "arms": results})
    for name, result in results.items():
        print(name, {k: result.get(k) for k in ("status", "bytes", "mean_vmaf", "p5_vmaf", "psnr_db")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--original-bytes", type=int, required=True)
    parser.add_argument("--ceiling", type=int, required=True)
    parser.add_argument("--aac", type=Path)
    run(parser.parse_args())
