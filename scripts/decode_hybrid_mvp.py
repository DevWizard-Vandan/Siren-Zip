"""Validate, evaluate, or export an experimental hybrid .neura file."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hybrid.enhancer import enhance_frame
from src.hybrid.package import HybridReader


def decode(path: Path, source_path: Path | None, export: Path | None, base_only: bool, preview: Path | None) -> None:
    if export is not None and export.exists():
        raise FileExistsError(export)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with HybridReader(path) as reader:
        video = reader.manifest["video"]
        width, height, frames = video["width"], video["height"], video["frames"]
        model = None if base_only else reader.make_model(device)
        base = reader.open_capture()
        source = None if source_path is None else cv2.VideoCapture(str(source_path))
        if source is not None and not source.isOpened():
            base.release()
            raise RuntimeError("Could not open the reference video")
        encoder = None
        if export is not None:
            encoder = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", f"{video['fps_num']}/{video['fps_den']}", "-i", "pipe:0",
                 "-i", str(reader.audio_path), "-map", "0:v:0", "-map", "1:a:0",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p",
                 "-c:a", "copy", "-shortest", str(export)],
                stdin=subprocess.PIPE,
            )
        total_error = 0.0
        total_values = 0
        enhanced_frames = 0
        samples = []
        try:
            for index in range(frames):
                ok, bgr = base.read()
                if not ok:
                    raise RuntimeError(f"Base ended before frame {index}")
                decoded = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if model is not None and reader.enhance_at(index):
                    decoded = enhance_frame(model, decoded, device)
                    enhanced_frames += 1
                if source is not None:
                    ok, reference_bgr = source.read()
                    if not ok:
                        raise RuntimeError(f"Source ended before frame {index}")
                    reference = cv2.cvtColor(
                        cv2.resize(reference_bgr, (width, height), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB,
                    )
                    total_error += cv2.norm(reference, decoded, cv2.NORM_L2SQR)
                    total_values += reference.size
                    if preview is not None and index in (0, frames // 2, frames - 2):
                        samples.append(cv2.cvtColor(np.concatenate((reference, decoded), axis=1), cv2.COLOR_RGB2BGR))
                if encoder is not None:
                    assert encoder.stdin is not None
                    encoder.stdin.write(np.ascontiguousarray(decoded).tobytes())
        finally:
            base.release()
            if source is not None:
                source.release()
            if encoder is not None:
                assert encoder.stdin is not None
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("FFmpeg export failed")
        if preview is not None and samples:
            preview.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview), np.concatenate(samples, axis=0))
        print(f"Decoded {frames} frames, {enhanced_frames} with neural enhancement")
        if total_values:
            psnr = 10 * math.log10(255.0**2 / max(total_error / total_values, 1e-12))
            print(f"Global PSNR at {width}x{height}: {psnr:.2f} dB")
        if export is not None:
            print(f"Viewing copy: {export} ({export.stat().st_size:,} bytes; its size is not the archive size)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--export", type=Path, help="Write a conventional MKV viewing copy")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    decode(args.file, args.source, args.export, args.base_only, args.preview)


if __name__ == "__main__":
    main()
