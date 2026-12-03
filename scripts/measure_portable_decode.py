"""Source-free CPU reconstruction correctness and timing on desktop systems.

Uses the existing SDR sparse/reference reader, not the earlier CNN hybrid.
Hashing is outside timed frame decoding. GUI/audio/display are excluded.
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
from scripts.collect_device_info import collect
from src.hybrid.sparse_residual import SparseReader


def measure(archive, repeats, expected_sha256):
    if type(repeats) is not int or not 1 <= repeats <= 5:
        raise ValueError("Use 1..5 repeats")
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    rows = []
    for _ in range(repeats):
        digest = hashlib.sha256()
        samples = []
        started = time.perf_counter()
        with SparseReader(archive) as reader:
            capture = reader.open_capture()
            video = reader.manifest["video"]
            first_ms = None
            try:
                for index in range(video["frames"]):
                    before = time.perf_counter()
                    ok, bgr = capture.read()
                    if not ok:
                        raise ValueError("Decode ended before the declared final frame")
                    rgb = reader.reconstruct(index, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    after = time.perf_counter()
                    if index == 0:
                        first_ms = (after - started) * 1000
                    if index >= 5:
                        samples.append((after - before) * 1000)
                    digest.update(rgb.tobytes())
                if capture.read()[0]:
                    raise ValueError("Unexpected extra decoded frame")
            finally:
                capture.release()
        actual = digest.hexdigest()
        if expected_sha256 is not None and actual != expected_sha256:
            raise ValueError("Reconstruction differs from the audited reference RGB hash")
        if not samples:
            raise ValueError("At least six frames are required for this timing protocol")
        frame_interval = 1000 * video["fps_den"] / video["fps_num"]
        rows.append({"frames": video["frames"], "timed_frames": len(samples), "open_to_first_rgb_ms": first_ms,
                     "mean_decode_ms": float(np.mean(samples)), "p95_decode_ms": float(np.percentile(samples, 95)),
                     "p99_decode_ms": float(np.percentile(samples, 99)),
                     "sequential_throughput_fps": 1000 / float(np.mean(samples)),
                     "fraction_above_source_frame_interval": float(np.mean(np.asarray(samples) > frame_interval)),
                     "reconstructed_rgb_sha256": actual})
    if hashlib.sha256(archive.read_bytes()).hexdigest() != archive_sha:
        raise ValueError("Archive changed during measurement")
    return {"complete": True, "archive_sha256": archive_sha,
            "geometry": video, "runs": rows, "expected_rgb_sha256": expected_sha256,
            "expected_hash_matched": None if expected_sha256 is None else True,
            "environment": collect(), "scope": "CPU software reconstruction; warm-up five frames excluded. Hashing, GUI, audio and display excluded from per-frame times. OS caches uncontrolled; no hardware playback or real-time presentation claim."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--expected-rgb-sha256")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats not in range(1, 6) or args.output.exists():
        parser.error("Use 1..5 repeats and a new output file")
    cv2.setNumThreads(4)
    report = measure(args.archive, args.repeats, args.expected_rgb_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(f"Completed {args.repeats} source-free decode runs; results in {args.output}")
