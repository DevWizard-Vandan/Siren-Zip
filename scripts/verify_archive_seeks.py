"""Compare randomly sought archive frames with sequential reconstruction."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.media_capture import BT709_RGB
from src.hybrid.sparse_residual import SparseReader


def frame_digest(reader, capture, index):
    ok, bgr = capture.read()
    if not ok:
        raise ValueError(f"Archive did not return frame {index}")
    rgb = reader.reconstruct(index, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def verify(archive, indexes):
    archive_hash = file_hash(archive)
    with SparseReader(archive) as reader:
        geometry = reader.manifest["video"]
        if reader.rgb_contract != BT709_RGB:
            raise ValueError("This verifier requires the indexed BT.709 reader")
        if not indexes or min(indexes) < 0 or max(indexes) >= geometry["frames"]:
            raise ValueError("Seek targets must lie within the archive frame range")
        wanted = set(indexes)
        reference = {}
        source = reader.open_capture()
        try:
            for index in range(max(wanted) + 1):
                if index in wanted:
                    reference[index] = frame_digest(reader, source, index)
                elif not source.grab():
                    raise ValueError(f"Sequential decode ended before frame {index}")
        finally:
            source.release()

        result = []
        seek = reader.open_capture()
        try:
            for index in indexes:
                started = time.perf_counter()
                if not seek.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError(f"Decoder rejected seek to {index}")
                actual = frame_digest(reader, seek, index)
                elapsed_ms = (time.perf_counter() - started) * 1000
                if actual != reference[index]:
                    raise ValueError(f"Seek to {index} differs from sequential output")
                timestamp = reader.video_start + Fraction(index * geometry["fps_den"], geometry["fps_num"])
                result.append({"frame": index, "timestamp_seconds": str(timestamp),
                               "rgb_sha256": actual, "request_to_rgb_hash_ms": elapsed_ms})
        finally:
            seek.release()

    if archive_hash != file_hash(archive):
        raise ValueError("Input archive changed during verification")
    return {"complete": True, "archive_sha256": archive_hash, "geometry": geometry,
            "seeks": result, "every_seek_matches_sequential_rgb": True,
            "scope": "Indexed CPU decode and RGB hashing; excludes GUI, audio and display"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new receipt path")
    cv2.setNumThreads(4)
    report = verify(args.archive, args.frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(f"All {len(report['seeks'])} seek targets match sequential RGB")
