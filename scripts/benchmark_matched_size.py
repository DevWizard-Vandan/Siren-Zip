"""Compare a hybrid archive with conventional controls at the same byte ceiling.

Controls are self-contained ZIP archives containing a video MP4, exactly the
same copied Opus payload and a manifest. ZIP is framing, not a new codec.
Two-pass video rate control is adjusted by measured total archive size.
Native RGB PSNR uses exact decoded frames, never a re-encoded viewing copy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.verify_hybrid_mvp import audio_hash, file_hash, psnr
from src.hybrid.enhancer import enhance_frame
from src.hybrid.package import HybridReader
from src.hybrid.audio_payload import audio_layout


CODECS = {
    "h264": ["-c:v", "libx264", "-preset", "slow"],
    "hevc": ["-c:v", "libx265", "-preset", "slow", "-tag:v", "hvc1"],
    "av1": ["-c:v", "libaom-av1", "-cpu-used", "4", "-row-mt", "1"],
}
CONTROL_PROFILE = "siren-conventional-control-v1"


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def control_archive(output: Path, video: Path, audio: bytes, geometry: dict, source_sha: str, codec: str,
                    audio_format: str = "opus") -> int:
    audio_name, audio_codec = audio_layout(audio_format)
    if (audio_name is None and audio) or (audio_name is not None and not audio):
        raise ValueError("Audio bytes do not match control layout")
    blobs = {"video.mp4": video.read_bytes()}
    if audio_name is not None:
        blobs[audio_name] = audio
    manifest = {"profile": CONTROL_PROFILE if audio_format == "opus" else "siren-conventional-control-v2", "source_sha256": source_sha, "video": geometry,
                "codec": codec, "audio_codec": audio_codec,
                "members": {name: {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
                            for name, blob in blobs.items()}}
    with zipfile.ZipFile(output, "x") as archive:
        archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True, separators=(",", ":")),
                         compress_type=zipfile.ZIP_DEFLATED)
        for name, blob in blobs.items():
            archive.writestr(name, blob, compress_type=zipfile.ZIP_STORED)
    return output.stat().st_size


def encode_attempt(source: Path, folder: Path, geometry: dict, codec: str, bitrate: int, threads: int,
                   color_contract: str | None = None) -> tuple[Path, dict]:
    if color_contract not in (None, "bt709-limited-to-full-rgb-v1"):
        raise ValueError("Unsupported control color contract")
    folder.mkdir()
    output = folder / "video.mp4"
    commands = []
    started = time.perf_counter()
    with (folder / "encoder.log").open("w", encoding="utf-8") as log:
        for pass_index in (1, 2):
            command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
                       "-nostats", "-progress", f"progress_pass{pass_index}.txt",
                       "-i", str(source), "-map", "0:v:0", "-an", "-sn", "-dn",
                       "-map_metadata", "-1", "-vf", f"scale={geometry['width']}:{geometry['height']}:flags=area",
                       *CODECS[codec], "-b:v", str(bitrate), "-threads", str(threads),
                       "-pix_fmt", "yuv420p", "-fps_mode", "passthrough"]
            if color_contract is not None:
                command += ["-color_range", "tv", "-colorspace", "bt709",
                            "-color_primaries", "bt709", "-color_trc", "bt709"]
            if codec == "hevc":
                params = f"pass={pass_index}:stats=x265-stats:pools={threads}:frame-threads=2:log-level=error"
                if color_contract is not None:
                    params += ":colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited"
                command += ["-x265-params", params]
            else:
                command += ["-pass", str(pass_index), "-passlogfile", "pass-stats"]
                if codec == "h264" and color_contract is not None:
                    command += ["-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709"]
            if pass_index == 1:
                command += ["-f", "null", "-"]
            else:
                command += [str(output)]
            commands.append(command)
            log.write(json.dumps(command) + "\n")
            log.flush()
            subprocess.run(command, cwd=folder, stdout=subprocess.DEVNULL, stderr=log, check=True)
    return output, {"bitrate_bps": bitrate, "commands": commands, "encode_seconds": time.perf_counter() - started}


def fit_control(source: Path, folder: Path, geometry: dict, codec: str, audio: bytes,
                source_sha: str, budget: int, tolerance: float, max_attempts: int, threads: int,
                audio_format: str = "opus", color_contract: str | None = None) -> dict:
    if color_contract not in (None, "bt709-limited-to-full-rgb-v1"):
        raise ValueError("Unsupported control color contract")
    summary_path = folder / "fit.json"
    if summary_path.exists():
        result = json.loads(summary_path.read_text(encoding="utf-8"))
        if result.get("color_contract") != color_contract:
            raise ValueError("Saved control has a different color contract")
        if file_hash(Path(result["video_path"])) != result["video_sha256"] or file_hash(Path(result["archive_path"])) != result["archive_sha256"]:
            raise ValueError(f"Saved {codec} control has changed")
        with zipfile.ZipFile(result["archive_path"]) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            audio_name, audio_codec = audio_layout(audio_format)
            if (manifest["source_sha256"] != source_sha or manifest["video"] != geometry or manifest["audio_codec"] != audio_codec
                    or (audio_name is not None and archive.read(audio_name) != audio)):
                raise ValueError("Saved control has different source, geometry or audio")
        if not 0 <= budget - result["total_bytes"] <= budget * tolerance:
            raise ValueError("Saved control has a different byte budget")
        print(f"Reusing verified {codec} control", flush=True)
        return result
    folder.mkdir(exist_ok=True)
    duration = geometry["frames"] * geometry["fps_den"] / geometry["fps_num"]
    available = budget - len(audio) - 2_000
    if available <= 0:
        raise ValueError("Byte ceiling cannot hold audio and framing")
    bitrate = max(10_000, int(available * 8 / duration * 0.998))
    attempts = []
    best = None
    for index in range(max_attempts):
        attempt_folder = folder / f"attempt_{index + 1}"
        if (attempt_folder / "attempt.json").exists():
            attempt = json.loads((attempt_folder / "attempt.json").read_text(encoding="utf-8"))
            if attempt.get("color_contract") != color_contract:
                raise ValueError("Saved encoding attempt has a different color contract")
            if attempt["bitrate_bps"] != bitrate or file_hash(attempt_folder / "control.zip") != attempt["archive_sha256"]:
                raise ValueError("Incomplete experiment resume does not match its saved attempt")
            video = attempt_folder / "video.mp4"
        else:
            if attempt_folder.exists():
                raise RuntimeError(f"Interrupted attempt has no completed record: {attempt_folder}. Use a fresh output directory.")
            print(f"{codec}: two-pass attempt {index + 1}, {bitrate:,} bit/s", flush=True)
            if color_contract is None:
                video, attempt = encode_attempt(source, attempt_folder, geometry, codec, bitrate, threads)
            else:
                video, attempt = encode_attempt(source, attempt_folder, geometry, codec, bitrate, threads,
                                                color_contract=color_contract)
            size = control_archive(attempt_folder / "control.zip", video, audio, geometry, source_sha, codec, audio_format)
            attempt.update({"total_bytes": size, "video_bytes": video.stat().st_size,
                            "archive_sha256": file_hash(attempt_folder / "control.zip")})
            if color_contract is not None:
                attempt["color_contract"] = color_contract
            save_json(attempt_folder / "attempt.json", attempt)
        attempts.append(attempt)
        size = attempt["total_bytes"]
        print(f"{codec}: {size:,} bytes ({size / budget:.4%} of ceiling)", flush=True)
        if size <= budget and (best is None or size > best["total_bytes"]):
            best = {**attempt, "attempt_folder": str(attempt_folder)}
        if size <= budget and (budget - size) / budget <= tolerance:
            break
        # Charge identical audio and measured manifest/container bytes, rather
        # than treating requested video bitrate as actual storage size.
        target_video = budget - (size - attempt["video_bytes"])
        proposed = max(10_000, int(bitrate * target_video / attempt["video_bytes"] * 0.998))
        if proposed == bitrate:
            proposed += -1 if size > budget else 1
        bitrate = proposed
    if best is None:
        raise RuntimeError(f"No {codec} attempt fits the byte ceiling")
    if (budget - best["total_bytes"]) / budget > tolerance:
        raise RuntimeError(f"{codec} underspends the ceiling by more than tolerance; increase --attempts")
    best_folder = Path(best.pop("attempt_folder"))
    video_path = folder / "video.mp4"
    archive_path = folder / "control.zip"
    shutil.copyfile(best_folder / "video.mp4", video_path)
    shutil.copyfile(best_folder / "control.zip", archive_path)
    result = {"codec": codec, "geometry": geometry, "video_path": str(video_path), "archive_path": str(archive_path),
              "video_sha256": file_hash(video_path), "archive_sha256": file_hash(archive_path),
              "total_bytes": best["total_bytes"], "video_bytes": best["video_bytes"],
              "byte_shortfall": budget - best["total_bytes"], "selected_attempt": best, "attempts": attempts}
    if color_contract is not None:
        result["color_contract"] = color_contract
    save_json(summary_path, result)
    return result


def evaluate(source_path: Path, reader: HybridReader, controls: list[dict], folder: Path, device: torch.device) -> dict:
    source = cv2.VideoCapture(str(source_path))
    base = reader.open_capture()
    captures = {control["codec"]: cv2.VideoCapture(control["video_path"]) for control in controls}
    model = reader.make_model(device)
    geometry = reader.manifest["video"]
    width, height = geometry["width"], geometry["height"]
    labels = ["hybrid_base_ablation", "hybrid_always", "hybrid_gated", *captures]
    scores = {label: {"native_sse": 0.0, "working_sse": 0.0, "working_values": 0, "native_psnr": [], "working_psnr": []} for label in labels}
    counts = {"native": 0, "working": 0}
    regressions_native = 0
    rows = []
    started = time.perf_counter()
    try:
        if not source.isOpened() or any(not capture.isOpened() for capture in captures.values()):
            raise RuntimeError("Could not open evaluation media")
        for index in range(geometry["frames"]):
            source_ok, source_bgr = source.read()
            base_ok, base_bgr = base.read()
            if not source_ok or not base_ok:
                raise RuntimeError(f"Source or hybrid base ended before frame {index}")
            native = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
            working = cv2.resize(native, (width, height), interpolation=cv2.INTER_AREA)
            decoded_base = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
            improved = enhance_frame(model, decoded_base, device)
            pictures = {"hybrid_base_ablation": decoded_base, "hybrid_always": improved,
                        "hybrid_gated": improved if reader.enhance_at(index) else decoded_base}
            for label, capture in captures.items():
                ok, bgr = capture.read()
                if not ok:
                    raise RuntimeError(f"{label} ended before frame {index}")
                pictures[label] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            row = {"frame": index, "gate": int(reader.enhance_at(index))}
            working_references = {(height, width): working}
            for label, rgb in pictures.items():
                control = next((item for item in controls if item["codec"] == label), None)
                expected = geometry if control is None else control.get("geometry", geometry)
                if rgb.shape != (expected["height"], expected["width"], 3):
                    raise ValueError(f"{label} dimensions differ from the recorded working resolution")
                key = rgb.shape[:2]
                if key not in working_references:
                    working_references[key] = cv2.resize(native, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
                target = working_references[key]
                enlarged = cv2.resize(rgb, (native.shape[1], native.shape[0]), interpolation=cv2.INTER_LINEAR)
                errors = {"native": cv2.norm(native, enlarged, cv2.NORM_L2SQR),
                          "working": cv2.norm(target, rgb, cv2.NORM_L2SQR)}
                for scale, error in errors.items():
                    score = psnr(error, native.size if scale == "native" else target.size)
                    scores[label][f"{scale}_sse"] += error
                    scores[label][f"{scale}_psnr"].append(score)
                    row[f"{label}_{scale}_psnr"] = score
                    row[f"{label}_{scale}_sse"] = error
                scores[label]["working_values"] += target.size
            regressions_native += row["hybrid_gated_native_sse"] > row["hybrid_base_ablation_native_sse"]
            counts["native"] += native.size
            counts["working"] += working.size
            rows.append(row)
            if index % 100 == 0:
                print(f"Compared {index + 1}/{geometry['frames']} frames", flush=True)
        if source.read()[0] or base.read()[0] or any(capture.read()[0] for capture in captures.values()):
            raise RuntimeError("Media contains more frames than the archive manifest")
    finally:
        for capture in [source, base, *captures.values()]:
            capture.release()
    with (folder / "per_frame.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    results = {}
    for label, score in scores.items():
        results[label] = {scale: {"global_rgb_psnr_db": psnr(score[f"{scale}_sse"], counts[scale] if scale == "native" else score["working_values"]),
                                 "mean_frame_rgb_psnr_db": float(np.mean(score[f"{scale}_psnr"])),
                                 "worst_frame_rgb_psnr_db": float(np.min(score[f"{scale}_psnr"]))}
                          for scale in ("native", "working")}
    return {"quality": results, "frames": len(rows), "native_regressing_gate_frames": regressions_native,
            "native_dimensions": {"width": native.shape[1], "height": native.shape[0]},
            "evaluation_seconds": time.perf_counter() - started}


def plot_results(report: dict, folder: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["hybrid_gated", *[control["codec"] for control in report["controls"]]]
    values = [report["quality"][label]["native"]["global_rgb_psnr_db"] for label in labels]
    sizes = [report["hybrid_bytes"], *[control["total_bytes"] for control in report["controls"]]]
    names = ["Hybrid", *[label.upper() for label in labels[1:]]]
    colors = ["#d97916"] + ["#2d6da3"] * (len(labels) - 1)
    fig, (quality_ax, size_ax) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    bars = quality_ax.bar(names, values, color=colors)
    quality_ax.set_ylabel("Global native RGB PSNR (dB)")
    quality_ax.set_ylim(0, max(values) * 1.15)
    quality_ax.bar_label(bars, fmt="%.2f")
    quality_ax.set_title(f"{report['frames']}-frame native-resolution comparison")
    bars = size_ax.bar(names, [size / 1_000_000 for size in sizes], color=colors)
    size_ax.bar_label(bars, fmt="%.3f")
    size_ax.axhline(report["hybrid_bytes"] / 1_000_000, color="black", linestyle="--", linewidth=1, label="Hybrid byte ceiling")
    size_ax.set_ylim(0, report["hybrid_bytes"] / 1_000_000 * 1.2)
    size_ax.set_ylabel("Entire self-contained archive (decimal MB)")
    size_ax.set_title("Video + identical audio + manifest")
    size_ax.legend(fontsize=8)
    control_geometry = report["controls"][0].get("geometry", report["geometry"])
    fig.suptitle(f"One clip / one size point; hybrid {report['geometry']['width']}×{report['geometry']['height']}; "
                 f"controls {control_geometry['width']}×{control_geometry['height']}; native comparison", fontsize=10)
    fig.savefig(folder / "comparison.png", dpi=180)
    fig.savefig(folder / "comparison.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("13 secs test video.mkv"))
    parser.add_argument("--hybrid", type=Path, default=Path("shangchi_13s_hybrid_mvp.neura"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/matched_size_2026_10_02"))
    parser.add_argument("--codecs", nargs="+", choices=tuple(CODECS), default=list(CODECS))
    parser.add_argument("--tolerance", type=float, default=0.0025, help="Maximum byte underspend as a fraction")
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--control-width", type=int)
    parser.add_argument("--control-height", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 < args.tolerance <= 0.01 or args.attempts < 1 or args.threads < 1 or len(set(args.codecs)) != len(args.codecs):
        raise ValueError("Invalid tolerance, attempts, threads or repeated codec")
    if (args.control_width is None) != (args.control_height is None):
        raise ValueError("Both control dimensions must be specified together")
    if args.control_width is not None and not (0 < args.control_width <= 4096 and 0 < args.control_height <= 2160
                                               and args.control_width % 2 == args.control_height % 2 == 0):
        raise ValueError("Invalid control dimensions for 4:2:0 encoding")
    source, hybrid, folder = args.source.resolve(), args.hybrid.resolve(), args.output_dir.resolve()
    source_sha, hybrid_sha = file_hash(source), file_hash(hybrid)
    config = {"source_sha256": source_sha, "hybrid_sha256": hybrid_sha, "codecs": args.codecs,
              "tolerance": args.tolerance, "threads": args.threads, "schema": 1}
    if args.control_width is not None:
        config.update({"control_width": args.control_width, "control_height": args.control_height, "schema": 2})
    if folder.exists() and any(folder.iterdir()):
        if not args.resume or json.loads((folder / "config.json").read_text(encoding="utf-8")) != config:
            raise ValueError("Output directory is occupied; use a fresh directory or resume identical settings")
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / "config.json", config)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with HybridReader(hybrid) as reader:
        if reader.manifest["source_sha256"] != source_sha:
            raise ValueError("Reference source hash does not match the hybrid")
        audio = reader.archive.read("audio.opus")
        reference_audio_hash, reference_audio_bytes = audio_hash(source)
        if audio_hash(reader.audio_path) != (reference_audio_hash, reference_audio_bytes):
            raise ValueError("Hybrid audio is not identical to source audio")
        controls = []
        control_geometry = dict(reader.manifest["video"])
        if args.control_width is not None:
            control_geometry.update(width=args.control_width, height=args.control_height)
        for codec in args.codecs:
            control = fit_control(source, folder / codec, control_geometry, codec, audio,
                                  source_sha, hybrid.stat().st_size, args.tolerance, args.attempts, args.threads)
            with zipfile.ZipFile(control["archive_path"]) as archive:
                if archive.read("audio.opus") != audio or archive.read("video.mp4") != Path(control["video_path"]).read_bytes():
                    raise ValueError("Control archive payloads differ from evaluated media")
            controls.append(control)
        report = {"config": config, "source": str(source), "hybrid": str(hybrid),
                  "source_bytes": source.stat().st_size, "hybrid_bytes": hybrid.stat().st_size,
                  "geometry": reader.manifest["video"], "controls": controls,
                  "audio": {"identical_payload_in_all_archives": True, "source_decoded_pcm_equal": True,
                            "float32_sha256": reference_audio_hash, "pcm_bytes": reference_audio_bytes},
                  "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                  "opencv": cv2.__version__, "platform": platform.platform(),
                                  "ffmpeg": subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]},
                  **evaluate(source, reader, controls, folder, device),
                  "limitations": ["Single clip, single size point", "Working dimensions are recorded separately for hybrid and controls",
                                  "Native output uses identical bilinear enlargement", "No perceptual or end-to-end playback claims",
                                  "Specific encoder configurations, not optimality over all settings",
                                  "Conventional controls use a separate ZIP manifest, not the hybrid player format"]}
        report["per_frame_csv_sha256"] = file_hash(folder / "per_frame.csv")
        save_json(folder / "report.json", report)
        plot_results(report, folder)
        for label, score in report["quality"].items():
            print(f"{label}: native {score['native']['global_rgb_psnr_db']:.4f} dB; working {score['working']['global_rgb_psnr_db']:.4f} dB", flush=True)
        print(f"Report: {folder / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
