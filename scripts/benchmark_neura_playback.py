"""Measure the current .neura decoder's frame generation latency.

Includes neural inference and conversion to a display-sized RGB array. It does
not include audio, GUI presentation, or monitor refresh, so it is not a claim of
end-to-end playback frame rate.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.streaming.stream_engine import StreamEngine


def run(path: Path, device: str, width: int, height: int, frames: int) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    engine = StreamEngine(str(path), device=device)
    try:
        fps = engine.header.base_fps
        for index in range(3):
            engine.render_at_time(index / fps, render_width=width, render_height=height, tone_map_mode="linear")
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        timings = []
        for index in range(3, 3 + frames):
            start = time.perf_counter()
            result = engine.render_at_time(index / fps, render_width=width, render_height=height, tone_map_mode="linear")
            if device == "cuda":
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
            if result.rgb_numpy.shape != (height, width, 3):
                raise RuntimeError("Decoder returned an unexpected frame size")
        ordered = sorted(timings)
        p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
        average = statistics.mean(timings)
        print(f"Device: {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}")
        print(f"Output: {width}x{height}, {frames} frames, source {fps:.3f} fps")
        print(f"Decode + RGB output: mean {average:.2f} ms, median {statistics.median(timings):.2f} ms, p95 {p95:.2f} ms")
        print(f"Sequential throughput: {1000 / average:.1f} frames/s (GUI and audio excluded)")
        if device == "cuda":
            print(f"Peak allocated CUDA memory during measured segment: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB")
    finally:
        engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--frames", type=int, default=30)
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.frames <= 0:
        raise ValueError("Width, height, and frame count must be positive")
    run(args.file, args.device, args.width, args.height, args.frames)


if __name__ == "__main__":
    main()
