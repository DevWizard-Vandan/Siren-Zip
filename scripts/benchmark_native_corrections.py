"""Falsification test: native AV1 versus AV1 plus charged sparse corrections.

Freeze a 3% video-budget correction allocation before testing all supported
project clips. Every archive uses the existing 540p AV1 archive's complete byte
ceiling, identical copied audio, and the source's native SDR geometry. This
tests known correction components; it does not assert neural or patent novelty.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.benchmark_matched_size import fit_control, save_json
from scripts.experiment_sparse_residual import audit, run as run_sparse
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.audio_payload import audio_layout, format_from_codec
from src.hybrid.package import open_archive
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse


def verified_report(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if file_hash(Path(result["archive"])) != result["archive_sha256"]:
        raise ValueError("Cached archive changed")
    if file_hash(path.parent / "per_frame.csv") != result["per_frame_csv_sha256"]:
        raise ValueError("Cached frame audit changed")
    return result


def run(args):
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    config = {"schema": 1, "reference_report_sha256": file_hash(args.report),
              "correction_fraction_of_non_audio_budget": .03, "top_tiles_per_frame": 64,
              "control_fit_tolerance": .01, "threads": 4,
              "geometry": "native", "codec": "libaom-av1 cpu-used=4 two-pass",
              "timing": "sequential benchmark; OpenCV operation and BLAS threads=4; decoder threads not capped"}
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Native experiment configuration changed")
    save_json(config_path, config)
    results = []
    rows = json.loads(args.report.read_text(encoding="utf-8"))["results"]
    with threadpool_limits(limits=4):
        cv2.setNumThreads(4)
        for row in rows:
            if row["status"] != "evaluated_conventional_reference":
                results.append({"source": row["source"], "status": row["status"], "reason": row.get("reason")})
                continue
            source, reference = Path(row["source"]), Path(row["archive"])
            if file_hash(source) != row["source_sha256"] or file_hash(reference) != row["archive_sha256"]:
                raise ValueError("Frozen experiment input changed")
            budget = reference.stat().st_size
            clip_folder = folder / source.stem
            clip_folder.mkdir(exist_ok=True)
            geometry = {**row["geometry"], "width": row["native_width"], "height": row["native_height"]}
            with open_archive(reference) as reader:
                audio_format = format_from_codec(reader.manifest["audio_codec"])
                member, _ = audio_layout(audio_format)
                audio = b"" if member is None else reader.archive.read(member)
            reserve = max(1024, int((budget - len(audio)) * .03))
            print(f"NATIVE {source.name}: ceiling={budget:,}, fixed correction reserve={reserve:,}", flush=True)
            started = time.perf_counter()
            control_folder = clip_folder / "av1_native"
            control_folder.mkdir(exist_ok=True)
            report_path = control_folder / "report.json"
            if report_path.exists():
                control = verified_report(report_path)
            else:
                fit = fit_control(source, control_folder, geometry, "av1", audio, row["source_sha256"],
                                  budget - 400, .01, 8, 4, audio_format=audio_format)
                archive = control_folder / f"{source.stem}_av1_native.neura"
                if not archive.exists():
                    pack_sparse(archive, Path(fit["video_path"]).read_bytes(), audio,
                                encode_records(np.empty(0, dtype=RECORD)), geometry, row["source_sha256"], "av1", audio_format=audio_format)
                if archive.stat().st_size > budget:
                    raise ValueError("Native control exceeds matched ceiling")
                measured = audit(archive, source, benchmark=True, per_frame_path=control_folder / "per_frame.csv")
                control = {"archive": str(archive), "archive_sha256": file_hash(archive), "bytes": archive.stat().st_size,
                           "source": str(source), "source_sha256": row["source_sha256"], "geometry": geometry,
                           "native_width": row["native_width"], "native_height": row["native_height"],
                           "control_fit": fit, **measured}
                save_json(report_path, control)
            sparse_folder = clip_folder / "sparse_native"
            sparse_path = sparse_folder / "report.json"
            if sparse_path.exists():
                sparse = verified_report(sparse_path)
            else:
                archive = sparse_folder / f"{source.stem}_sparse_native.neura"
                run_sparse(SimpleNamespace(source=source, hybrid=reference, output_dir=sparse_folder, output=archive,
                                           codec="av1", reserve_bytes=reserve, top_per_frame=64,
                                           width=geometry["width"], height=geometry["height"], threads=4))
                sparse = verified_report(sparse_path)
            base_score = sparse["quality"]["base_native"]["global_rgb_psnr_db"]
            corrected_score = sparse["quality"]["corrected_native"]["global_rgb_psnr_db"]
            control_score = control["quality"]["base_native"]["global_rgb_psnr_db"]
            result = {"source": str(source), "status": "evaluated", "source_sha256": row["source_sha256"],
                      "source_bytes": source.stat().st_size, "byte_ceiling": budget, "geometry": geometry,
                      "reserve_bytes": reserve, "av1_540_bytes": row["bytes"],
                      "av1_540_native_psnr_db": row["global_native_rgb_psnr_db"],
                      "av1_native_bytes": control["bytes"], "av1_native_psnr_db": control_score,
                      "sparse_native_bytes": sparse["bytes"], "sparse_base_psnr_db": base_score,
                      "sparse_corrected_psnr_db": corrected_score,
                      "correction_gain_over_own_base_db": corrected_score - base_score,
                      "correction_gain_over_full_budget_av1_db": corrected_score - control_score,
                      "actual_size_difference_from_control": sparse["bytes"] - control["bytes"],
                      "regressing_native_frames": sparse["regressing_native_frames"],
                      "audio_identical": sparse["audio_identical"] and control["audio_identical"],
                      "control_report": str(report_path), "sparse_report": str(sparse_path),
                      "elapsed_seconds": time.perf_counter() - started}
            results.append(result)
            save_json(clip_folder / "comparison.json", result)
            print(f"RESULT {source.stem}: full-budget AV1={control_score:.4f}, corrected={corrected_score:.4f}, delta={corrected_score-control_score:+.4f} dB", flush=True)
            save_json(folder / "report.json", {"config": config, "results": results, "complete": False})
    save_json(folder / "report.json", {"config": config, "results": results, "complete": True,
              "environment": {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count()},
              "limitations": ["Known spatial residual components; no neural or novelty claim", "One rate and fixed allocation on five short SDR clips",
                              "Common byte ceilings, not identical achieved bytes; differences reported without padding",
                              "RGB PSNR is not subjective or HDR quality", "Decoder benchmarks exclude player, audio and display; no 60-FPS certification"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("runs/project_dataset_av1_540_2026_10_02/report.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/native_corrections_2026_10_02"))
    run(parser.parse_args())
