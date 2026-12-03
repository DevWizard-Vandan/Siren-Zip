"""Create and audit explicitly tagged BT.709 references from native AV1 controls.

Only zero-correction controls can be migrated. Reuses compressed video/audio
bytes without encoding and leaves all previous archives and results intact.
Every source/base frame is checked against an independent FFmpeg conversion.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import av
import cv2
from scripts.benchmark_matched_size import save_json
from scripts.experiment_sparse_residual import audit
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.audio_payload import audio_layout, format_from_codec
from src.hybrid.media_capture import BT709_RGB, PyAVCapture
from src.hybrid.sparse_residual import SparseReader, pack_sparse


def compare_ffmpeg(path, geometry, log_path):
    command = ["ffmpeg", "-v", "error", "-threads", "4", "-i", str(path), "-map", "0:v:0",
               "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bilinear",
               "-pix_fmt", "bgr24", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    size = geometry["width"] * geometry["height"] * 3
    digest = hashlib.sha256()
    capture = PyAVCapture(path, geometry["frames"], Fraction(geometry["fps_num"], geometry["fps_den"]),
                           rgb_contract=BT709_RGB)
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log)
            try:
                for index in range(geometry["frames"]):
                    reference = process.stdout.read(size)
                    ok, frame = capture.read()
                    if not ok or len(reference) != size or frame.shape != (geometry["height"], geometry["width"], 3):
                        raise ValueError(f"Frame count/geometry differs at {index}: {path}")
                    if frame.tobytes() != reference:
                        raise ValueError(f"PyAV/FFmpeg BT.709 RGB differs at frame {index}: {path}")
                    digest.update(reference)
                if process.stdout.read(1):
                    raise ValueError(f"Extra source/base frames: {path}")
                if process.wait() != 0:
                    raise RuntimeError(f"FFmpeg conversion failed: {log_path}")
            except BaseException:
                process.kill()
                process.wait()
                raise
            finally:
                process.stdout.close()
    finally:
        capture.release()
    return {"frames": geometry["frames"], "identical_bgr_samples": True,
            "bgr_sha256": digest.hexdigest(), "ffmpeg_command": command}


def run(args):
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    config = {"schema": 1, "input_report_sha256": file_hash(args.report), "rgb_contract": BT709_RGB,
              "migration": "zero records only; unchanged compressed video/audio", "frame_sampling": "all"}
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("BT.709 audit settings changed; use a new directory")
    save_json(config_path, config)
    original = json.loads(args.report.read_text(encoding="utf-8"))
    if not original["complete"]:
        raise ValueError("Finish the native control experiment before color auditing")
    results = []
    for row in original["results"]:
        if row["status"] != "evaluated":
            results.append({"source": row["source"], "status": row["status"], "reason": row.get("reason")})
            continue
        source = Path(row["source"])
        control = json.loads(Path(row["control_report"]).read_text(encoding="utf-8"))
        if file_hash(source) != row["source_sha256"] or file_hash(Path(control["archive"])) != control["archive_sha256"]:
            raise ValueError("Frozen source or native archive changed")
        clip_folder = folder / source.stem
        clip_folder.mkdir(exist_ok=True)
        output = clip_folder / f"{source.stem}_av1_bt709.neura"
        with SparseReader(Path(control["archive"])) as reader:
            if len(reader.records):
                raise ValueError("Cannot migrate legacy correction coefficients to BT.709")
            audio_format = format_from_codec(reader.manifest["audio_codec"])
            audio_name, _ = audio_layout(audio_format)
            audio = b"" if audio_name is None else reader.archive.read(audio_name)
            geometry = reader.manifest["video"]
            if not output.exists():
                pack_sparse(output, reader.archive.read("video.mp4"), audio, reader.archive.read("residual.bin"),
                            geometry, row["source_sha256"], reader.manifest["codec"], audio_format=audio_format,
                            rgb_contract=BT709_RGB)
            with SparseReader(output) as migrated:
                if (migrated.rgb_contract != BT709_RGB or migrated.manifest["video"] != geometry
                        or migrated.manifest["source_sha256"] != row["source_sha256"]
                        or migrated.manifest["members"] != reader.manifest["members"]):
                    raise ValueError("Existing BT.709 reference differs from its native control")
                print(f"BT.709 all-frame independent audit: {source.name}", flush=True)
                source_check = compare_ffmpeg(source, geometry, clip_folder / "source_conversion.log")
                base_check = compare_ffmpeg(migrated.base_path, geometry, clip_folder / "base_conversion.log")
        if output.stat().st_size > row["byte_ceiling"]:
            raise ValueError("New color contract exceeds the complete native experiment byte ceiling")
        measured = audit(output, source, per_frame_path=clip_folder / "per_frame.csv")
        result = {"source": str(source), "source_sha256": row["source_sha256"], "status": "evaluated_bt709_reference",
                  "archive": str(output), "archive_sha256": file_hash(output), "geometry": geometry,
                  "bytes": output.stat().st_size, "byte_ceiling": row["byte_ceiling"],
                  "source_size_ratio": output.stat().st_size / source.stat().st_size,
                  "compressed_payloads_unchanged": True, "legacy_archive_sha256": control["archive_sha256"],
                  "rgb_contract": BT709_RGB, "source_decoder_check": source_check, "base_decoder_check": base_check,
                  **measured}
        save_json(clip_folder / "report.json", result)
        results.append(result)
        print(f"BT.709 native RGB PSNR={result['quality']['base_native']['global_rgb_psnr_db']:.4f}, audio identical={result['audio_identical']}", flush=True)
        save_json(folder / "report.json", {"config": config, "results": results, "complete": False})
    save_json(folder / "report.json", {"config": config, "results": results, "complete": True,
              "environment": {"python": platform.python_version(), "pyav": av.__version__, "pyav_libraries": av.library_versions,
                              "opencv": cv2.__version__, "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]},
              "limitations": ["Color decoding correction, not improved compression", "Gamma-encoded BT.709 RGB, not display ICC or transfer-function conversion",
                              "Five development clips at one storage budget", "Legacy corrections/models require new fitting under the BT.709 contract",
                              "HDR, full-range, untagged and other matrices remain unsupported by this new contract"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("runs/native_corrections_2026_10_02/report.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/bt709_references_2026_10_02"))
    run(parser.parse_args())
