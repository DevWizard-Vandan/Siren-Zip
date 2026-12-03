"""Frozen development screen for a charged clip-fitted RGB postfilter."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.benchmark_matched_size import save_json
from scripts.experiment_sparse_residual import audit
from scripts.measure_archive_perceptual import measure
from scripts.verify_hybrid_mvp import file_hash, psnr
from src.hybrid.fitted_filter import apply_filter, encode_filter, fit_filter
from src.hybrid.media_capture import BT709_RGB, PyAVCapture
from src.hybrid.sparse_residual import RECORD, SparseReader, encode_records, pack_sparse


def fit(source: Path, reader: SparseReader) -> tuple[np.ndarray, dict]:
    video = reader.manifest["video"]
    reference = PyAVCapture(source, video["frames"], Fraction(video["fps_num"], video["fps_den"]),
                            rgb_contract=BT709_RGB)
    base = reader.open_capture()
    gram, cross = np.zeros((3, 10, 10)), np.zeros((3, 10))
    samples, sampled_frames = 0, 0
    started = time.perf_counter()
    try:
        for index in range(video["frames"]):
            if index % 8:
                if not reference.grab() or not base.grab():
                    raise ValueError("Training video ended early")
                continue
            ok_ref, target = reference.read()
            ok_base, decoded = base.read()
            if not ok_ref or not ok_base or target.shape != decoded.shape:
                raise ValueError("Training reference and base geometry or frame count differ")
            target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB).astype(np.float64)
            decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float64)
            padded = np.pad(decoded, ((1, 1), (1, 1), (0, 0)), mode="edge")
            center = decoded[::16, ::16]
            neighbors = [padded[y:y + video["height"]:16, x:x + video["width"]:16] - center
                         for y in range(3) for x in range(3) if (y, x) != (1, 1)]
            features = np.stack([*neighbors, center, np.ones_like(center)], axis=-1).reshape(-1, 3, 10)
            residual = (target[::16, ::16] - center).reshape(-1, 3)
            for channel in range(3):
                matrix = features[:, channel]
                gram[channel] += matrix.T @ matrix
                cross[channel] += matrix.T @ residual[:, channel]
            samples += len(features)
            sampled_frames += 1
        if reference.read()[0] or base.read()[0]:
            raise ValueError("Training video has extra frames")
    finally:
        reference.release()
        base.release()
    coefficients = fit_filter(gram, cross, samples)
    return coefficients, {"samples_per_channel": samples, "sampled_frames": sampled_frames,
                          "seconds": time.perf_counter() - started, "coefficients": coefficients.tolist()}


def select_gate(source: Path, reader: SparseReader, coefficients: np.ndarray) -> tuple[bytes, dict]:
    video = reader.manifest["video"]
    reference = PyAVCapture(source, video["frames"], Fraction(video["fps_num"], video["fps_den"]),
                            rgb_contract=BT709_RGB)
    base = reader.open_capture()
    gate = bytearray((video["frames"] + 7) // 8)
    base_sse, always_sse, gated_sse, selected = 0., 0., 0., 0
    try:
        for index in range(video["frames"]):
            ok_ref, target = reference.read()
            ok_base, decoded = base.read()
            if not ok_ref or not ok_base:
                raise ValueError("Gate evaluation ended early")
            target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
            decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            corrected = apply_filter(decoded, coefficients)
            before = cv2.norm(target, decoded, cv2.NORM_L2SQR)
            after = cv2.norm(target, corrected, cv2.NORM_L2SQR)
            base_sse += before
            always_sse += after
            gated_sse += min(before, after)
            if after < before:
                gate[index // 8] |= 1 << (index % 8)
                selected += 1
        if reference.read()[0] or base.read()[0]:
            raise ValueError("Gate evaluation has extra frames")
    finally:
        reference.release()
        base.release()
    values = video["frames"] * video["width"] * video["height"] * 3
    return bytes(gate), {"selected_frames": selected, "frames": video["frames"],
                         "base_sse": base_sse, "always_sse": always_sse, "gated_sse": gated_sse,
                         "always_psnr_db": psnr(always_sse, values), "gated_psnr_db": psnr(gated_sse, values)}


def decode_without_source(archive: Path) -> str:
    digest = hashlib.sha256()
    with SparseReader(archive) as reader:
        capture = reader.open_capture()
        try:
            for index in range(reader.manifest["video"]["frames"]):
                ok, bgr = capture.read()
                if not ok:
                    raise ValueError("Source-free decode ended early")
                digest.update(reader.reconstruct(index, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).tobytes())
        finally:
            capture.release()
    return digest.hexdigest()


def verify_metric_reproduction(baseline: Path, folder: Path, recorded: dict, measured: dict) -> None:
    old_log = baseline.parent / "perceptual/vmaf_frames.json"
    new_log = folder / "baseline_perceptual/vmaf_frames.json"
    if (file_hash(old_log) != recorded["frame_log_sha256"]
            or measured["reconstructed_rgb_sha256"] != recorded["reconstructed_rgb_sha256"]
            or measured["config"] != recorded["config"]):
        raise ValueError("Independent baseline metric inputs differ from frozen evidence")
    old_quality = json.loads(old_log.read_text())
    new_quality = json.loads(new_log.read_text())
    # libvmaf logs wall-clock processing throughput as fps. It is not a score.
    old_quality.pop("fps", None)
    new_quality.pop("fps", None)
    if old_quality != new_quality:
        raise ValueError("Independent baseline per-frame metrics differ from frozen evidence")


def run_case(row: dict, folder: Path) -> dict:
    source, baseline = Path(row["source"]), Path(row["archive"])
    if file_hash(source) != row["source_sha256"] or file_hash(baseline) != row["archive_sha256"]:
        raise ValueError("Frozen source or baseline archive changed")
    report_path = folder / "report.json"
    if report_path.exists():
        result = json.loads(report_path.read_text())
        if (result["baseline_sha256"] != row["archive_sha256"]
                or result["source_sha256"] != row["source_sha256"]):
            raise ValueError("Saved filter case has different inputs")
        for path, digest in result["evidence_hashes"].items():
            if file_hash(Path(path)) != digest:
                raise ValueError("Saved filter evidence changed")
        return result
    if folder.exists():
        raise ValueError(f"Partial case exists without a completed receipt: {folder}")
    folder.mkdir(parents=True)
    print(f"FILTER {source.stem}: fitting frozen 20% AV1 base", flush=True)
    with SparseReader(baseline) as reader:
        if reader.rgb_contract != BT709_RGB or len(reader.records):
            raise ValueError("Screen requires an uncorrected BT.709 base")
        coefficients, fitting = fit(source, reader)
        gate, selection = select_gate(source, reader, coefficients)
        archive = folder / f"{source.stem}_fitted_filter.neura"
        size = pack_sparse(archive, reader.archive.read("video.mp4"), reader.archive.read("audio.m4a"),
                           encode_records(np.empty(0, dtype=RECORD)), reader.manifest["video"],
                           row["source_sha256"], "av1", audio_format="aac", rgb_contract=BT709_RGB,
                           fitted_filter=encode_filter(coefficients), filter_gate=gate)
    print(f"FILTER {source.stem}: {selection['selected_frames']}/{selection['frames']} selected; auditing", flush=True)
    baseline_audit = audit(baseline, source, benchmark=True, per_frame_path=folder / "baseline_frames.csv")
    candidate_audit = audit(archive, source, benchmark=True, per_frame_path=folder / "candidate_frames.csv")
    if (baseline_audit["quality"] != row["quality"] or baseline_audit["frames"] != row["frames"]
            or baseline_audit["per_frame_csv_sha256"] != row["per_frame_csv_sha256"]):
        raise ValueError("Independent baseline audit differs from frozen evidence")
    if candidate_audit["quality"]["corrected_native"]["global_rgb_psnr_db"] != selection["gated_psnr_db"]:
        raise ValueError("Stored reconstruction differs from encoder gate evaluation")
    if candidate_audit["regressing_native_frames"]:
        raise ValueError("Stored gated reconstruction regresses in RGB error")
    baseline_metrics = measure(baseline, source, folder / "baseline_perceptual")
    verify_metric_reproduction(baseline, folder, row["perceptual"], baseline_metrics)
    metrics = measure(archive, source, folder / "candidate_perceptual")
    offline_hash = decode_without_source(archive)
    if offline_hash != metrics["reconstructed_rgb_sha256"]:
        raise ValueError("Source-free decoder differs from metric reconstruction")
    baseline_psnr = baseline_audit["quality"]["base_native"]["global_rgb_psnr_db"]
    candidate_psnr = candidate_audit["quality"]["corrected_native"]["global_rgb_psnr_db"]
    added_p95 = (candidate_audit["decode"]["modes"]["corrected"]["p95_ms"]
                 - candidate_audit["decode"]["modes"]["base"]["p95_ms"])
    evidence = [archive, folder / "baseline_frames.csv", folder / "candidate_frames.csv",
                folder / "baseline_perceptual/vmaf_frames.json", folder / "candidate_perceptual/vmaf_frames.json"]
    result = {"source": str(source), "source_sha256": row["source_sha256"], "source_bytes": source.stat().st_size,
              "baseline": str(baseline), "baseline_sha256": row["archive_sha256"], "baseline_bytes": row["bytes"],
              "archive": str(archive), "archive_sha256": file_hash(archive), "bytes": size,
              "extra_bytes": size - row["bytes"], "target_bytes": row["target_bytes"],
              "within_ceiling": size <= row["target_bytes"], "source_size_ratio": size / row["source_bytes"],
              "baseline_psnr_db": baseline_psnr, "candidate_psnr_db": candidate_psnr,
              "psnr_gain_db": candidate_psnr - baseline_psnr,
              "vmaf_change": metrics["vmaf_mean"] - baseline_metrics["vmaf_mean"],
              "ssim_change": metrics["float_ssim_mean"] - baseline_metrics["float_ssim_mean"],
              "added_p95_decode_ms": added_p95, "fitting": fitting, "selection": selection,
              "baseline_audit": baseline_audit, "candidate_audit": candidate_audit,
              "baseline_perceptual": baseline_metrics, "candidate_perceptual": metrics,
              "source_free_rgb_sha256": offline_hash,
              "evidence_hashes": {str(path): file_hash(path) for path in evidence}}
    save_json(report_path, result)
    print(f"RESULT {source.stem}: {result['psnr_gain_db']:+.4f} dB, {result['vmaf_change']:+.4f} VMAF, "
          f"{result['extra_bytes']:+,} bytes, added p95 {added_p95:.2f} ms", flush=True)
    return result


def run(args):
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    config = {"date": "2026-11-12", "input_report_sha256": file_hash(args.report),
              "protocol_sha256": file_hash(Path("docs/research/protocols/FITTED_FILTER_PROTOCOL_2026_11_12.md")),
              "code_hashes": {path: file_hash(Path(path)) for path in
                              ["scripts/experiment_fitted_filter.py", "src/hybrid/fitted_filter.py",
                               "src/hybrid/sparse_residual.py", "scripts/measure_archive_perceptual.py"]},
              "ratio": .20, "clips": args.clips, "opencv_threads": 4, "blas_threads": 4,
              "python": platform.python_version(), "platform": platform.platform()}
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Frozen filter configuration changed; use a new directory")
    save_json(config_path, config)
    study = json.loads(args.report.read_text())
    if not study["complete"]:
        raise ValueError("Input baseline study is incomplete")
    rows = [row for row in study["results"] if row["status"] == "evaluated" and row["codec"] == "av1"
            and row["target_ratio"] == .20 and (not args.clips or Path(row["source"]).stem in args.clips)]
    expected = set(args.clips) if args.clips else {"01_faces_speech", "02_fast_action", "03_camera_pan", "04_dark_scene", "06_animation"}
    if {Path(row["source"]).stem for row in rows} != expected:
        raise ValueError("Screen inputs differ from requested five supported clips")
    results = []
    cv2.setNumThreads(4)
    with threadpool_limits(limits=4):
        for row in rows:
            results.append(run_case(row, folder / Path(row["source"]).stem))
            save_json(folder / "report.json", {"config": config, "complete": False, "results": results})
    checks = {"all_five_clips": len(results) == 5,
              "all_within_ceiling": all(row["within_ceiling"] for row in results),
              "three_psnr_gains_at_least_0_10_db": sum(row["psnr_gain_db"] >= .10 for row in results) >= 3,
              "nonnegative_mean_vmaf_change": float(np.mean([row["vmaf_change"] for row in results])) >= 0,
              "no_vmaf_regression_over_0_20": all(row["vmaf_change"] >= -.20 for row in results),
              "added_p95_at_most_8_ms": all(row["added_p95_decode_ms"] <= 8 for row in results)}
    save_json(folder / "report.json", {"config": config, "complete": True, "results": results,
                                      "promotion_checks": checks, "promote": all(checks.values()),
                                      "scope": "Same-base development screen with charged extra bytes; requires new matched-byte controls and held-out tests before efficiency claims"})
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("runs/rate_sweep_2026_10_09/report.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/fitted_filter_2026_11_12"))
    parser.add_argument("--clips", nargs="*")
    run(parser.parse_args())
