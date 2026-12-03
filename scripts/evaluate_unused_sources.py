"""Frozen silent VP9-source evaluation with explicit color assumptions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np

from scripts.benchmark_matched_size import fit_control, save_json
from scripts.experiment_fitted_filter import decode_without_source
from scripts.experiment_sparse_residual import audit
from scripts.measure_archive_perceptual import measure
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.media_capture import BT709_RGB
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse


SOURCES = {
    "Johnny": "58e58fb9d7f980b241123b04146058b12f386f59a6a56db6f293199824772ace",
    "KristenAndSara": "7d32a6d6864804b986832272ed570a2e4b43552d5958fc1f614d1e7e0fbd2436",
}


def planar_hash(path: Path) -> tuple[str, int]:
    command = ["ffmpeg", "-v", "error", "-threads", "4", "-i", str(path), "-map", "0:v:0",
               "-an", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    digest, size = hashlib.sha256(), 0
    try:
        for block in iter(lambda: process.stdout.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
        if process.wait() != 0:
            raise RuntimeError("Reference preservation decode failed")
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.kill()
            process.wait()
    return digest.hexdigest(), size


def prepare(name: str, folder: Path) -> dict:
    original = folder / f"{name}_1280x720_60.webm"
    url = f"https://media.xiph.org/video/derf/webm/{original.name}"
    if not original.exists():
        partial = original.with_suffix(".webm.part")
        with urllib.request.urlopen(url, timeout=40) as response, partial.open("xb") as output:
            total = 0
            for block in iter(lambda: response.read(1024 * 1024), b""):
                total += len(block)
                if total > 15_000_000:
                    raise ValueError("Download exceeded its frozen size bound")
                output.write(block)
        if file_hash(partial) != SOURCES[name]:
            raise ValueError("Downloaded source differs from frozen hash")
        partial.rename(original)
    if file_hash(original) != SOURCES[name]:
        raise ValueError("Original source differs from frozen hash")
    receipt = folder / f"{name}.json"
    if receipt.exists():
        row = json.loads(receipt.read_text())
        if row["original_sha256"] != SOURCES[name] or file_hash(Path(row["reference"])) != row["reference_sha256"]:
            raise ValueError("Preserved reference changed")
        return row
    reference = folder / f"{name}_bt709_interpretation.ffv1.mkv"
    command = ["ffmpeg", "-v", "error", "-n", "-threads", "4", "-i", str(original), "-map", "0:v:0", "-an",
               "-vf", "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
               "-c:v", "ffv1", "-level", "3", "-slicecrc", "1", "-threads", "4", "-pix_fmt", "yuv420p",
               "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-fps_mode", "passthrough", str(reference)]
    subprocess.run(command, check=True)
    original_samples, reference_samples = planar_hash(original), planar_hash(reference)
    if original_samples != reference_samples or original_samples[1] != 601 * 1280 * 720 * 3 // 2:
        raise ValueError("Reference normalization altered decoded YUV samples or frame count")
    row = {"name": name, "original": str(original), "original_bytes": original.stat().st_size,
           "original_sha256": SOURCES[name], "reference": str(reference), "reference_sha256": file_hash(reference),
           "source_page": "https://media.xiph.org/video/derf/", "url": url, "rights": "public domain per Xiph catalog",
           "color": "controlled BT.709 interpretation; original matrix/primaries/transfer unspecified",
           "decoded_planar_sha256": original_samples[0], "decoded_planar_bytes": original_samples[1],
           "geometry": {"width": 1280, "height": 720, "frames": 601, "fps_num": 60, "fps_den": 1},
           "audio": "none", "preservation_command": command}
    save_json(receipt, row)
    print(f"PREPARED {name}: all 601 frames sample-identical", flush=True)
    return row


def run(args):
    sources, folder = args.sources.resolve(), args.output_dir.resolve()
    sources.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    config = {"protocol_sha256": file_hash(Path("docs/research/protocols/HELDOUT_PROTOCOL_2026_11_12.md")), "original_hashes": SOURCES,
              "runner_sha256": file_hash(Path(__file__)), "ratios": [.20, .30], "codec": "av1", "threads": 4,
              "encoder_sha256": file_hash(Path("scripts/benchmark_matched_size.py")),
              "reader_sha256": file_hash(Path("src/hybrid/sparse_residual.py")),
              "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]}
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Frozen unused-source configuration changed")
    save_json(config_path, config)
    cv2.setNumThreads(4)
    rows = [prepare(name, sources) for name in SOURCES]
    save_json(sources / "manifest.json", rows)
    results = []
    for row in rows:
        source = Path(row["reference"])
        for ratio in config["ratios"]:
            destination = folder / row["name"] / f"{round(ratio * 100)}pct"
            destination.mkdir(parents=True, exist_ok=True)
            report_path = destination / "report.json"
            if report_path.exists():
                result = json.loads(report_path.read_text())
                for path, digest in result.get("evidence_hashes", {}).items():
                    if file_hash(Path(path)) != digest:
                        raise ValueError("Unused-source evidence changed")
            else:
                ceiling = math.floor(row["original_bytes"] * ratio)
                print(f"ENCODING {row['name']} {ratio:.0%}: ceiling {ceiling:,} bytes", flush=True)
                fit = fit_control(source, destination, row["geometry"], "av1", b"", row["reference_sha256"],
                                  ceiling - 1024, .01, 12, 4, audio_format="none", color_contract=BT709_RGB)
                archive = destination / f"{row['name']}_av1.neura"
                if not archive.exists():
                    pack_sparse(archive, Path(fit["video_path"]).read_bytes(), b"", encode_records(np.empty(0, dtype=RECORD)),
                                row["geometry"], row["reference_sha256"], "av1", audio_format="none", rgb_contract=BT709_RGB)
                size = archive.stat().st_size
                if not 0 <= ceiling - size <= ceiling * .02:
                    raise ValueError("Complete unused-source archive exceeds frozen byte tolerance")
                measured = audit(archive, source, per_frame_path=destination / "per_frame.csv")
                metric = measure(archive, source, destination / "perceptual")
                offline = decode_without_source(archive)
                if offline != metric["reconstructed_rgb_sha256"]:
                    raise ValueError("Source-free reconstruction differs from quality audit")
                evidence = [archive, destination / "per_frame.csv", destination / "perceptual/vmaf_frames.json"]
                result = {"name": row["name"], "source": row, "ratio": ratio, "target_bytes": ceiling,
                          "archive": str(archive), "bytes": size, "source_size_ratio": size / row["original_bytes"],
                          "control_fit": fit, "audit": measured, "perceptual": metric,
                          "source_free_rgb_sha256": offline,
                          "evidence_hashes": {str(path): file_hash(path) for path in evidence}}
                save_json(report_path, result)
                print(f"RESULT {row['name']} {ratio:.0%}: {size:,} bytes; "
                      f"PSNR {measured['quality']['base_native']['global_rgb_psnr_db']:.3f}; VMAF {metric['vmaf_mean']:.3f}", flush=True)
            results.append(result)
            save_json(folder / "report.json", {"config": config, "complete": False, "results": results})
    save_json(folder / "report.json", {"config": config, "complete": True, "results": results,
                                      "scope": "Two previously unused conversation sources; silent native AV1; controlled BT.709 interpretation; original VP9 byte denominators"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("datasets/heldout_2026_11_12"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/heldout_2026_11_12"))
    run(parser.parse_args())
