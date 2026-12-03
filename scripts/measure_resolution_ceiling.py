"""Measure the quality ceiling imposed by a lower-resolution video representation.

This deliberately uses source frames only: any difference is caused by resizing,
before a neural model or quantization introduces additional error.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2


def measure(source: Path, sizes: list[tuple[int, int]], stride: int = 1) -> None:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Could not open source: {source}")
    totals = {size: 0.0 for size in sizes}
    pixels = 0
    frame_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_count % stride:
                frame_count += 1
                continue
            height, width = frame.shape[:2]
            for size in sizes:
                reduced = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                restored = cv2.resize(reduced, (width, height), interpolation=cv2.INTER_LINEAR)
                totals[size] += cv2.norm(frame, restored, cv2.NORM_L2SQR)
            pixels += frame.size
            frame_count += 1
    finally:
        capture.release()
    if not frame_count:
        raise ValueError(f"Source has no decoded video frames: {source}")
    print(f"Compared {math.ceil(frame_count / stride)} of {frame_count} source frames at {width}x{height}")
    for size in sizes:
        mse = totals[size] / pixels
        psnr = 10.0 * math.log10(255.0**2 / max(mse, 1e-12))
        print(f"Downsample to {size[0]}x{size[1]}, restore to native: {psnr:.2f} dB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--sizes", nargs="+", default=["960x540", "1920x1080"])
    parser.add_argument("--stride", type=int, default=1, help="Analyze every Nth frame")
    args = parser.parse_args()
    if args.stride <= 0:
        raise ValueError("Stride must be positive")
    sizes = []
    for value in args.sizes:
        width, height = (int(part) for part in value.lower().split("x"))
        if width <= 0 or height <= 0:
            raise ValueError("Resize dimensions must be positive")
        sizes.append((width, height))
    measure(args.source, sizes, args.stride)


if __name__ == "__main__":
    main()
