"""Compare trained float and stored INT8 neural chunks against training frames."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import compress_quality_budget as quality
from src.model.quantizer import dequantize_state_dict


@torch.no_grad()
def squared_error(model: torch.nn.Module, frames: np.ndarray, device: str) -> tuple[float, int]:
    model.eval()
    total_error = 0.0
    total_values = 0
    denominator = max(1, len(frames) - 1)
    for start in range(0, len(frames), 4):
        batch = frames[start:start + 4]
        times = (torch.arange(start, start + len(batch), device=device) / denominator).unsqueeze(-1)
        target = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
        with torch.amp.autocast("cuda", enabled=device == "cuda"):
            predicted = model(times)
        total_error += float((predicted.float() - target).square().sum().item())
        total_values += target.numel()
    return total_error, total_values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--chunks", type=int, default=2)
    args = parser.parse_args()
    if args.chunks <= 0:
        raise ValueError("chunks must be positive")
    quality.MODEL_OPTIONS = quality.ADAPTIVE_MODEL_OPTIONS
    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        raise ValueError(f"Could not open source: {args.source}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_per_chunk = math.ceil(frame_count / args.chunks)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    errors = {"float": 0.0, "int8": 0.0}
    total_values = 0
    try:
        for chunk_index in range(args.chunks):
            frames = []
            for _ in range(frames_per_chunk):
                ok, bgr = capture.read()
                if not ok:
                    break
                resized = cv2.resize(bgr, (quality.WIDTH, quality.HEIGHT), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
            if not frames:
                break
            data = np.stack(frames)
            model = quality.make_model(device, len(frames))
            checkpoint = torch.load(args.checkpoint_dir / f"chunk_{chunk_index:02d}_train.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(checkpoint["model"])
            error, count = squared_error(model, data, device)
            errors["float"] += error
            total_values += count
            quantized = torch.load(args.checkpoint_dir / f"chunk_{chunk_index:02d}_quantized.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(dequantize_state_dict(quantized["tensors"], torch.device(device)))
            error, _ = squared_error(model, data, device)
            errors["int8"] += error
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    finally:
        capture.release()
    if not total_values:
        raise ValueError("No decoded frames")
    for name, error in errors.items():
        psnr = -10.0 * math.log10(max(error / total_values, 1e-12))
        print(f"{name}: {psnr:.2f} dB at {quality.WIDTH}x{quality.HEIGHT}")


if __name__ == "__main__":
    main()
