"""Refresh native CPU decoder timings after encoding and metric jobs finish.

Keeps initial audit timings intact and supplies a separate canonical timing
record for the summary. Requested OpenCV operation threads=4, decoder auto.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.benchmark_matched_size import save_json
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.sparse_residual import SparseReader


def measure(archive, corrected):
    timings, digest = [], hashlib.sha256()
    with SparseReader(archive) as reader:
        capture = reader.open_capture()
        try:
            for index in range(reader.manifest["video"]["frames"]):
                start = time.perf_counter()
                ok, bgr = capture.read()
                if not ok:
                    raise ValueError("Timing decoder ended early")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if corrected:
                    rgb = reader.reconstruct(index, rgb)
                elapsed = (time.perf_counter() - start) * 1000
                if index >= 5:
                    timings.append(elapsed)
                digest.update(rgb.tobytes())
            if capture.read()[0]:
                raise ValueError("Timing decoder returned extra frames")
        finally:
            capture.release()
    return {"frames": len(timings), "mean_ms": float(np.mean(timings)), "p95_ms": float(np.percentile(timings, 95)),
            "p99_ms": float(np.percentile(timings, 99)), "throughput_fps": 1000 / float(np.mean(timings)),
            "fraction_above_60fps_deadline": float(np.mean(np.asarray(timings) > 1000 / 60)),
            "reconstructed_rgb_sha256": digest.hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/native_corrections_2026_10_02"))
    args = parser.parse_args()
    folder = args.directory.resolve()
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    perceptual = json.loads((folder / "perceptual_summary.json").read_text(encoding="utf-8"))
    if not report["complete"] or not perceptual["complete"]:
        raise ValueError("Finish encodes and perceptual metric jobs before refreshing timings")
    metrics = {(row["source"], row["method"]): row for row in perceptual["results"]}
    cv2.setNumThreads(4)
    # CLI process lifetime: keep the same BLAS setting as the frozen encoder.
    thread_limit = threadpool_limits(limits=4)
    results = []
    for row in report["results"]:
        if row["status"] != "evaluated":
            continue
        for method, key, modes in (("av1_native", "control_report", ("base",)),
                                   ("sparse_native", "sparse_report", ("base", "corrected"))):
            audit = json.loads(Path(row[key]).read_text(encoding="utf-8"))
            archive = Path(audit["archive"])
            sha = file_hash(archive)
            metric = metrics[row["source"], method]
            if sha != audit["archive_sha256"] or sha != metric["config"]["archive_sha256"]:
                raise ValueError("Timing input changed after quality evaluation")
            print(f"Sequential timing refresh: {archive.name}", flush=True)
            timed = {mode: measure(archive, mode == "corrected") for mode in modes}
            reconstructed = timed["base" if method == "av1_native" else "corrected"]
            if reconstructed["reconstructed_rgb_sha256"] != metric["reconstructed_rgb_sha256"]:
                raise ValueError("Timing reconstruction differs from perceptual input")
            results.append({"source": row["source"], "method": method, "archive_sha256": sha, "modes": timed})
    save_json(folder / "quiet_decode.json", {"results": results, "opencv_threads": 4, "warmup_frames": 5,
              "collection": "sequential refresh after encoding and perceptual jobs complete; other desktop load/thermal state not controlled",
              "scope": "CPU base decode + RGB + optional sparse correction, hashing outside timed region; GUI/audio/display/loading excluded; codec threads automatic"})
