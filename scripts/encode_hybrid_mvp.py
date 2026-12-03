"""Build the experimental base-plus-neural .neura profile from one SDR video.

The source Opus stream is copied unchanged. The neural model is trained only
against decoded source/base frames; it is not a replacement for the base layer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hybrid.enhancer import ResidualEnhancer, enhance_frame, serialize_model
from src.hybrid.package import write_package


def probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,width,height,nb_frames,nb_read_frames,r_frame_rate,avg_frame_rate,codec_type,pix_fmt,color_transfer,color_primaries,start_time,channels,sample_rate:format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    return json.loads(result.stdout)


def source_frames(source: cv2.VideoCapture, base: cv2.VideoCapture, width: int, height: int):
    index = 0
    while True:
        source_ok, source_bgr = source.read()
        base_ok, base_bgr = base.read()
        if not source_ok and not base_ok:
            break
        if source_ok != base_ok:
            raise RuntimeError(f"Source and base frames diverged at frame {index}")
        reference = cv2.cvtColor(cv2.resize(source_bgr, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        if base_bgr.shape[:2] != (height, width):
            raise ValueError("Base video dimensions do not match the encoder profile")
        decoded = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
        yield index, reference, decoded
        index += 1


def sample_patches(reference: np.ndarray, decoded: np.ndarray, count: int, patch: int, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = reference.shape[:2]
    if height < patch or width < patch:
        raise ValueError("Patch exceeds the training frame")
    # Half the crops focus on high-error parts of the decoded base frame.
    error = np.mean(np.abs(reference.astype(np.int16) - decoded.astype(np.int16)), axis=2)
    ys, xs = np.unravel_index(np.argpartition(error.reshape(-1), -count // 2)[-count // 2:], error.shape)
    locations = []
    for index in range(count):
        if index < count // 2:
            x = min(max(0, int(xs[index]) - patch // 2), width - patch)
            y = min(max(0, int(ys[index]) - patch // 2), height - patch)
        else:
            x = rng.randrange(width - patch + 1)
            y = rng.randrange(height - patch + 1)
        locations.append((x, y))
    inputs = np.stack([decoded[y:y + patch, x:x + patch] for x, y in locations])
    targets = np.stack([reference[y:y + patch, x:x + patch] for x, y in locations])
    return torch.from_numpy(inputs).permute(0, 3, 1, 2), torch.from_numpy(targets).permute(0, 3, 1, 2)


def encode_base(source: Path, base: Path, width: int, height: int, bitrate_kbps: int) -> None:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
         "-map", "0:v:0", "-an", "-vf", f"scale={width}:{height}:flags=area",
         "-c:v", "libx264", "-preset", "slow", "-b:v", f"{bitrate_kbps}k",
         "-maxrate", f"{int(bitrate_kbps * 1.3)}k", "-bufsize", f"{int(bitrate_kbps * 2.6)}k",
         "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", str(base)],
        check=True,
    )


def train(source_path: Path, base_path: Path, epochs: int, patch: int, device: torch.device) -> ResidualEnhancer:
    torch.manual_seed(2026)
    random.seed(2026)
    np.random.seed(2026)
    model = ResidualEnhancer().to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    width, height = 960, 540
    started = time.perf_counter()
    for epoch in range(epochs):
        source = cv2.VideoCapture(str(source_path))
        base = cv2.VideoCapture(str(base_path))
        if not source.isOpened() or not base.isOpened():
            raise RuntimeError("Could not open training videos")
        total_loss = 0.0
        updates = 0
        rng = random.Random(2026 + epoch)
        try:
            for _, reference, decoded in source_frames(source, base, width, height):
                input_uint8, target_uint8 = sample_patches(reference, decoded, 6, patch, rng)
                input_batch = input_uint8.to(device=device, dtype=torch.float32) / 255.0
                target_batch = target_uint8.to(device=device, dtype=torch.float32) / 255.0
                optimizer.zero_grad(set_to_none=True)
                predicted = model(input_batch)
                loss = F.mse_loss(predicted, target_batch)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach())
                updates += 1
        finally:
            source.release()
            base.release()
        print(f"epoch {epoch + 1}/{epochs}: patch MSE {total_loss / max(1, updates):.6f}, {updates} frames, {time.perf_counter() - started:.0f}s", flush=True)
    return model.eval()


def measure_and_gate(source_path: Path, base_path: Path, model: ResidualEnhancer, device: torch.device) -> tuple[bytes, dict]:
    source = cv2.VideoCapture(str(source_path))
    base = cv2.VideoCapture(str(base_path))
    if not source.isOpened() or not base.isOpened():
        raise RuntimeError("Could not open evaluation videos")
    gate = bytearray()
    base_error = 0.0
    enhanced_error = 0.0
    gated_error = 0.0
    values = 0
    enhanced_frames = 0
    count = 0
    try:
        for index, reference, decoded in source_frames(source, base, 960, 540):
            improved = enhance_frame(model, decoded, device)
            base_sse = cv2.norm(reference, decoded, cv2.NORM_L2SQR)
            enhanced_sse = cv2.norm(reference, improved, cv2.NORM_L2SQR)
            use = enhanced_sse < base_sse
            if index % 8 == 0:
                gate.append(0)
            if use:
                gate[-1] |= 1 << (index % 8)
                enhanced_frames += 1
            base_error += base_sse
            enhanced_error += enhanced_sse
            gated_error += min(base_sse, enhanced_sse)
            values += reference.size
            count += 1
    finally:
        source.release()
        base.release()
    if not count:
        raise RuntimeError("No video frames decoded")
    def quality(error: float) -> float:
        return 10 * math.log10(255.0**2 / max(error / values, 1e-12))
    return bytes(gate), {
        "frames": count,
        "enhanced_frames": enhanced_frames,
        "base_psnr": quality(base_error),
        "always_enhanced_psnr": quality(enhanced_error),
        "gated_psnr": quality(gated_error),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("13 secs test video.mkv"))
    parser.add_argument("--output", type=Path, default=Path("shangchi_13s_hybrid_mvp.neura"))
    parser.add_argument("--base", type=Path, help="Optional pre-encoded 960x540 base MP4")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patch", type=int, default=96)
    parser.add_argument("--budget-percent", type=float, default=30.0)
    args = parser.parse_args()
    if args.epochs <= 0 or not 1 <= args.patch <= 540 or not 0 < args.budget_percent <= 100:
        raise ValueError("Invalid training or byte-budget setting")
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    source_digest = hashlib.sha256()
    with args.source.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            source_digest.update(chunk)
    source_sha = source_digest.hexdigest()
    info = probe(args.source)
    video_stream = next(stream for stream in info["streams"] if stream["codec_type"] == "video")
    audio_stream = next((stream for stream in info["streams"] if stream["codec_type"] == "audio"), None)
    if sorted(stream["codec_type"] for stream in info["streams"]) != ["audio", "video"]:
        raise ValueError("This MVP supports exactly one video and one audio track; it cannot preserve extra tracks")
    if audio_stream is None or audio_stream["codec_name"] != "opus":
        raise ValueError("This MVP requires a source Opus track for exact passthrough")
    if audio_stream.get("channels") != 2 or int(audio_stream.get("sample_rate", 0)) != 48000:
        raise ValueError("This MVP is validated only for stereo 48 kHz Opus")
    if video_stream["width"] * 9 != video_stream["height"] * 16:
        raise ValueError("This MVP currently supports 16:9 SDR video")
    if (video_stream.get("pix_fmt") != "yuv420p"
            or video_stream.get("color_transfer") in ("smpte2084", "arib-std-b67")
            or video_stream.get("color_primaries") == "bt2020"):
        raise ValueError("This MVP accepts only 8-bit SDR yuv420p; HDR must not be silently converted")
    if video_stream.get("avg_frame_rate") != video_stream["r_frame_rate"]:
        raise ValueError("This MVP requires constant frame rate")
    if any(abs(float(stream.get("start_time", 0))) > 0.025 for stream in (video_stream, audio_stream)):
        raise ValueError("This MVP requires audio/video streams starting near zero")
    fps_num, fps_den = (int(part) for part in video_stream["r_frame_rate"].split("/"))
    budget = int(args.source.stat().st_size * args.budget_percent / 100)
    with tempfile.TemporaryDirectory(prefix="siren_hybrid_encode_") as folder:
        audio_path = Path(folder) / "audio.opus"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(args.source),
                        "-map", "0:a:0", "-vn", "-c:a", "copy", str(audio_path)], check=True)
        audio = audio_path.read_bytes()
        if args.base is None:
            base_path = Path(folder) / "base.mp4"
            duration = float(info["format"]["duration"])
            bitrate_kbps = max(100, int((budget - len(audio) - 140_000) * 8 / max(duration, 1) / 1000))
            encode_base(args.source, base_path, 960, 540, bitrate_kbps)
        else:
            base_path = args.base
        base_info = probe(base_path)
        base_video = next(stream for stream in base_info["streams"] if stream["codec_type"] == "video")
        if (base_video["width"], base_video["height"], base_video["codec_name"]) != (960, 540, "h264"):
            raise ValueError("Base must be 960x540 H.264 for this profile")
        if base_video["r_frame_rate"] != video_stream["r_frame_rate"] or base_video.get("avg_frame_rate") != video_stream.get("avg_frame_rate"):
            raise ValueError("Base and source frame rates differ")
        if base_path.stat().st_size + len(audio) + 100_000 > budget:
            raise ValueError("Base leaves insufficient budget for the model and container; use a smaller base")
        source_count = int(video_stream.get("nb_frames") or video_stream.get("nb_read_frames") or 0)
        base_count = int(base_video.get("nb_frames") or base_video.get("nb_read_frames") or 0)
        if source_count <= 0 or base_count != source_count:
            raise ValueError("Base and source frame counts differ")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training on {device}; base {base_path.stat().st_size:,} bytes; audio {len(audio):,} bytes; budget {budget:,}", flush=True)
        model = train(args.source, base_path, args.epochs, args.patch, device)
        gate, scores = measure_and_gate(args.source, base_path, model, device)
        model_bytes = serialize_model(model)
        size = write_package(args.output, base_path.read_bytes(), audio, model_bytes, gate,
                             width=960, height=540, fps_num=fps_num, fps_den=fps_den,
                             frames=scores["frames"], source_sha256=source_sha)
        if size > budget:
            args.output.unlink()
            raise RuntimeError(f"Hybrid file exceeds budget: {size:,} > {budget:,} bytes")
        report = {"output": str(args.output.resolve()), "bytes": size,
                  "ratio": size / args.source.stat().st_size, "source_sha256": source_sha,
                  "training": {"seed": 2026, "epochs": args.epochs, "patch": args.patch,
                               "patches_per_frame": 6, "optimizer": "Adam", "learning_rate": 0.001,
                               "device": str(device), "torch": torch.__version__},
                  "elapsed_seconds": time.perf_counter() - started, **scores}
        report_path = args.output.with_suffix(".training.json")
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
