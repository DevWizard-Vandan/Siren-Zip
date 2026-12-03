"""Evaluate a frozen CQ ladder in increasing complete archive size."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
from scripts.audit_archive import source_facts
from scripts.benchmark_matched_size import save_json
from scripts.experiment_segment_allocation import encode, evaluate
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.media_capture import BT709_RGB
from src.hybrid.quality_gate import QualityPolicy
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse


LEVELS = {
    "vidyo4": (44, 39.5, 38.562, 38, 37, 36, 34, 32),
    "boxing": (62.288, 59.5, 56, 50, 46, 45),
}


def quality_checks(row, policy):
    psnr, average, weak = (row[k] for k in ("psnr_db", "mean_vmaf", "p5_vmaf"))
    return {"psnr": math.isfinite(psnr) and psnr >= policy.min_rgb_psnr_db,
            "mean_vmaf": policy.min_mean_vmaf <= average <= 100,
            "p5_vmaf": policy.min_p5_vmaf <= weak <= 100}


def existing_trials(experiment):
    trials, media = {}, {}
    for arm in ("whole", "whole_refined"):
        folder = experiment / arm
        for row in json.loads((folder / "attempts.json").read_text()):
            trials[float(row["cq"])] = row["video_sha256"]
        media.update({file_hash(path): path for path in folder.glob("*.mp4")})
    return trials, media


def existing_audits(experiment, source):
    reports = json.loads((experiment / "result.json").read_text())
    if not reports["complete"] or reports["config"]["source"] != source:
        raise ValueError("Earlier source or experiment differs from the frozen input")
    reused = {}
    for folder, row in (("whole", reports["arms"]["whole"]),
                        ("whole_refined", json.loads((experiment / "whole_refined/result.json").read_text()))):
        if "archive" not in row:
            continue
        archive = Path(row["archive"])
        metric_folder = experiment / folder / "perceptual"
        metric = json.loads((metric_folder / "perceptual_metrics.json").read_text())
        if (file_hash(archive) != row["archive_sha256"] or archive.stat().st_size != row["bytes"]
                or metric["config"]["source_sha256"] != source["sha256"]
                or metric["config"]["archive_sha256"] != row["archive_sha256"]
                or file_hash(metric_folder / "vmaf_frames.json") != row["vmaf_log_sha256"]
                or metric["vmaf_mean"] != row["mean_vmaf"] or metric["vmaf_p5"] != row["p5_vmaf"]
                or row["rgb_sha256"] != metric["reconstructed_rgb_sha256"]):
            raise ValueError("Earlier audited source, archive or metrics changed")
        with zipfile.ZipFile(archive) as packed:
            manifest = json.loads(packed.read("manifest.json"))
        reused[manifest["members"]["video.mp4"]["sha256"]] = row
    return reused


def run(case, experiment, output):
    experiment, output = experiment.resolve(), output.resolve()
    baseline = json.loads((experiment / "config.json").read_text())
    original_bytes = baseline["original_bytes"]
    source = Path(baseline["source"]["path"])
    facts = source_facts(source)
    if (facts != baseline["source"] or facts["audio_tracks"] or facts["timeline"] != {
            "video_start_num": 0, "video_start_den": 1} or not facts["timing_supported"]):
        raise ValueError("Search requires the same zero-start silent SDR reference")
    manifest = json.loads(Path("datasets/quality_holdout_2026_11_18/manifest.json").read_text())
    acquired = next(row for row in manifest if row["reference_sha256"] == facts["sha256"])
    original = Path(acquired["original"])
    if original.stat().st_size != original_bytes or file_hash(original) != acquired["original_sha256"]:
        raise ValueError("Original compressed denominator changed")

    cv2.setNumThreads(4)
    prior, media = existing_trials(experiment)
    reused = existing_audits(experiment, facts)
    policy = QualityPolicy()
    config = {"case": case, "levels": list(LEVELS[case]), "policy": asdict(policy),
              "original_bytes": original_bytes, "original_sha256": acquired["original_sha256"],
              "reference_sha256": facts["sha256"], "geometry": facts["video"],
              "protocol_sha256": file_hash(Path("docs/research/protocols/QUALITY_FIRST_PROTOCOL_2026_11_18.md")),
              "runner_sha256": file_hash(Path(__file__)),
              "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]}
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "config.json", config)
    candidates, ordered = [], []
    for cq in LEVELS[case]:
        folder = output / f"cq{cq}"
        folder.mkdir()
        reused_video = prior.get(float(cq))
        seconds = None
        if reused_video in media:
            video = media[reused_video]
        else:
            video = folder / "video.mp4"
            seconds = encode(source, video, cq, facts["video"]["fps_num"])
        digest = file_hash(video)
        archive = folder / "candidate.neura"
        size = pack_sparse(archive, video.read_bytes(), b"", encode_records(np.empty(0, dtype=RECORD)),
                           facts["video"], facts["sha256"], "av1", audio_format="none", rgb_contract=BT709_RGB)
        row = {"requested_cq": cq, "video": str(video), "video_sha256": digest,
               "bytes": size, "source_ratio": size / original_bytes,
               "candidate_archive_sha256": file_hash(archive), "encode_seconds_here": seconds,
               "status": "unmeasured" if size < original_bytes else "not_smaller_than_source"}
        candidates.append(row)
        if size < original_bytes:
            ordered.append((row, folder, video, digest))
        save_json(output / "report.json", {"complete": False, "config": config, "candidates": candidates})

    passing = None
    measured_here = {}
    for row, folder, video, digest in sorted(ordered, key=lambda item: item[0]["bytes"]):
        # evaluate() verifies the assembled size. Leave the already packed
        # evidence intact and write independent verification to its own folder.
        measurement = reused.get(digest) or measured_here.get(digest)
        if measurement is None:
            verification = folder / "verification"
            verification.mkdir()
            measurement = evaluate(source, video, verification, facts, b"", original_bytes - 1)
            measured_here[digest] = measurement
        if measurement["bytes"] != row["bytes"] or measurement["frames"] != facts["video"]["frames"]:
            raise ValueError("Candidate measurement differs from the packaged archive")
        checks = quality_checks(measurement, policy)
        row.update({"quality": {k: measurement[k] for k in ("psnr_db", "mean_vmaf", "p5_vmaf")},
                    "checks": checks, "verified_archive": measurement["archive"],
                    "verified_archive_sha256": measurement["archive_sha256"],
                    "rgb_sha256": measurement["rgb_sha256"],
                    "status": "passes_quality_screen" if all(checks.values()) else "quality_below_screen",
                    "reused_audit": digest in reused})
        print(case, row["requested_cq"], row["bytes"], row["quality"], row["status"], flush=True)
        if all(checks.values()):
            passing = row
            break
        save_json(output / "report.json", {"complete": False, "config": config, "candidates": candidates})

    report = {"complete": True, "config": config, "candidates": candidates,
              "recommended_action": "viewing_review" if passing else "keep_original",
              "smallest_tested_pass": passing,
              "passes_at_30pct": passing is not None and passing["bytes"] * 10 <= original_bytes * 3}
    save_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=LEVELS)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.case, args.experiment, args.output)
