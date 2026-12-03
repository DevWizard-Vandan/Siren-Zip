"""Measure neural or conventional decoded frames against a source video."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.streaming.stream_engine import StreamEngine


def evaluate(source: Path, candidate: Path, width: int, height: int, preview: Path | None) -> None:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Could not open source: {source}")

    engine = StreamEngine(str(candidate), device="cuda") if candidate.suffix.lower() == ".neura" else None
    candidate_capture = None if engine is not None else cv2.VideoCapture(str(candidate))
    if candidate_capture is not None and not candidate_capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open candidate: {candidate}")
    source_bytes = source.stat().st_size
    candidate_bytes = candidate.stat().st_size
    fps = engine.header.base_fps if engine is not None else float(capture.get(cv2.CAP_PROP_FPS))
    frame_psnr: list[float] = []
    total_squared_error = 0.0
    total_values = 0
    per_chunk: dict[int, list[float]] = {}
    preview_rows: list[np.ndarray] = []
    try:
        frame_index = 0
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            reference = cv2.cvtColor(
                cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            if engine is not None:
                result = engine.render_at_time(
                    frame_index / fps,
                    render_width=width,
                    render_height=height,
                    tone_map_mode="linear",
                )
                reconstructed = result.rgb_numpy
                chunk_index = result.chunk_idx
            else:
                ok_candidate, candidate_bgr = candidate_capture.read()
                if not ok_candidate:
                    break
                reconstructed = cv2.cvtColor(
                    cv2.resize(candidate_bgr, (width, height), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2RGB,
                )
                chunk_index = 0
            diff = reference.astype(np.int16) - reconstructed.astype(np.int16)
            squared_error = float(np.square(diff.astype(np.float32)).sum())
            mse = squared_error / diff.size
            quality = 10.0 * math.log10(255.0**2 / max(mse, 1e-12))
            frame_psnr.append(quality)
            per_chunk.setdefault(chunk_index, []).append(quality)
            if preview is not None and frame_index in (0, 150, 330):
                row = np.concatenate((reference, reconstructed), axis=1)
                row_bgr = cv2.cvtColor(row, cv2.COLOR_RGB2BGR)
                cv2.putText(row_bgr, f"Frame {frame_index}: source", (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(row_bgr, "candidate", (width + 12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                preview_rows.append(row_bgr)
            total_squared_error += squared_error
            total_values += diff.size
            frame_index += 1
    finally:
        if engine is not None:
            engine.close()
        if candidate_capture is not None:
            candidate_capture.release()
        capture.release()

    if not frame_psnr:
        raise RuntimeError("No source frames decoded")
    global_mse = total_squared_error / total_values
    global_psnr = 10.0 * math.log10(255.0**2 / max(global_mse, 1e-12))
    print(f"Source: {source} ({source_bytes:,} bytes)")
    print(f"Candidate: {candidate} ({candidate_bytes:,} bytes, {candidate_bytes / source_bytes:.2%})")
    print(f"Compared {len(frame_psnr)} frames at {width}x{height}")
    print(f"Global PSNR: {global_psnr:.2f} dB")
    print(f"Mean frame PSNR: {np.mean(frame_psnr):.2f} dB")
    print(f"Worst frame PSNR: {min(frame_psnr):.2f} dB")
    print("Chunk mean PSNR:", ", ".join(
        f"{chunk + 1}={np.mean(values):.2f} dB" for chunk, values in per_chunk.items()
    ))
    if preview is not None and preview_rows:
        preview.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview), np.concatenate(preview_rows, axis=0))
        print(f"Preview: {preview}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    evaluate(args.source, args.candidate, args.width, args.height, args.preview)


if __name__ == "__main__":
    main()
