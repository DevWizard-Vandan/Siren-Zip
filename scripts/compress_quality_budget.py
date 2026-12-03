"""Train a scene-chunked neural video within 30% of the source size.

The source Opus audio is copied without re-encoding. Model size and chunk
count can be varied while the writer enforces the final byte budget.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.compress_cinema_compact import extract_original_audio
from src.container.neura_v2_writer import NeuraV2Writer
from src.ingestion.universal_demuxer import UniversalDemuxer
from src.model.perceptual_nerv import PerceptualNeRVVideo
from src.model.quantizer import dequantize_state_dict, quantize_model


WIDTH = 960
HEIGHT = 540
SMALL_MODEL_OPTIONS = dict(
    num_freqs=16,
    stem_dim=48,
    target_height=HEIGHT,
    target_width=WIDTH,
    color_space="rgb",
    channels=[48, 32, 24, 16, 16, 16, 8, 8],
    mlp_dims=(96, 176),
)

FULL_MODEL_OPTIONS = dict(
    num_freqs=16,
    stem_dim=64,
    target_height=HEIGHT,
    target_width=WIDTH,
    color_space="rgb",
    channels=[64, 48, 32, 24, 16, 16, 8, 8],
    mlp_dims=(128, 256),
)

ADAPTIVE_MODEL_OPTIONS = dict(FULL_MODEL_OPTIONS, frame_code_dim=64)

MODEL_OPTIONS = SMALL_MODEL_OPTIONS


def make_model(device: str, num_frames: int = 0) -> PerceptualNeRVVideo:
    options = dict(MODEL_OPTIONS)
    if options.get("frame_code_dim"):
        options["num_frames"] = num_frames
    return PerceptualNeRVVideo(**options).to(device)


@torch.no_grad()
def psnr(model: PerceptualNeRVVideo, times: torch.Tensor, targets: torch.Tensor) -> float:
    model.eval()
    squared_error = 0.0
    total_pixels = 0
    for indices in torch.arange(len(times), device=times.device).split(4):
        with torch.amp.autocast("cuda", enabled=times.is_cuda):
            predictions = model(times[indices])
        diff = predictions.float() - targets[indices]
        squared_error += float(diff.square().sum().item())
        total_pixels += diff.numel()
    mse = squared_error / max(1, total_pixels)
    return -10.0 * math.log10(max(mse, 1e-12))


def train_chunk(
    frames: np.ndarray,
    chunk_index: int,
    work_dir: Path,
    epochs: int,
    batch_size: int,
    device: str,
    init_dir: Path | None,
) -> tuple[list, float]:
    quantized_path = work_dir / f"chunk_{chunk_index:02d}_quantized.pt"
    if quantized_path.exists():
        saved = torch.load(quantized_path, map_location="cpu", weights_only=False)
        print(f"[Chunk {chunk_index + 1}] Reusing completed training", flush=True)
        return saved["tensors"], float(saved["psnr"])

    targets = torch.from_numpy(frames).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
    times = (
        torch.arange(len(frames), device=device, dtype=torch.float32)
        / max(1, len(frames) - 1)
    ).unsqueeze(-1)
    model = make_model(device, len(frames))
    if init_dir is not None and model.frame_codes is not None:
        source_path = init_dir / f"chunk_{chunk_index:02d}_train.pt"
        saved = torch.load(source_path, map_location="cpu", weights_only=False)
        initial = saved["model"]
        updated = model.state_dict()
        for name, value in initial.items():
            if name == "stem_mlp.0.weight":
                updated[name][:, :value.shape[1]] = value
            elif name in updated and updated[name].shape == value.shape:
                updated[name] = value
        model.load_state_dict(updated)
        print(f"[Chunk {chunk_index + 1}] Initialized from {source_path}", flush=True)
    learning_rate = 5e-4 if init_dir is not None else 1.5e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    checkpoint_path = work_dir / f"chunk_{chunk_index:02d}_train.pt"
    first_epoch = 1
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        first_epoch = int(saved["epoch"]) + 1
        print(f"[Chunk {chunk_index + 1}] Resuming at epoch {first_epoch}", flush=True)

    started = time.perf_counter()
    for epoch in range(first_epoch, epochs + 1):
        model.train()
        for indices in torch.randperm(len(frames), device=device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                predictions = model(times[indices])
                loss = F.l1_loss(predictions, targets[indices])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        if epoch % 10 == 0 or epoch == epochs:
            print(
                f"[Chunk {chunk_index + 1}] epoch {epoch}/{epochs}, "
                f"loss {loss.item():.5f}, elapsed {time.perf_counter() - started:.0f}s",
                flush=True,
            )
        if epoch % 20 == 0 or epoch == epochs:
            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
            }
            temp_path = checkpoint_path.with_suffix(".tmp")
            torch.save(checkpoint, temp_path)
            os.replace(temp_path, checkpoint_path)

    float_psnr = psnr(model, times, targets)
    quantized = quantize_model(model)
    model.load_state_dict(dequantize_state_dict(quantized, torch.device(device)), strict=True)
    quantized_psnr = psnr(model, times, targets)
    print(
        f"[Chunk {chunk_index + 1}] PSNR {float_psnr:.2f} dB before INT8, "
        f"{quantized_psnr:.2f} dB after INT8",
        flush=True,
    )
    torch.save({"tensors": quantized, "psnr": quantized_psnr}, quantized_path)
    del model, targets, times
    if device == "cuda":
        torch.cuda.empty_cache()
    return quantized, quantized_psnr


def compress(input_path: Path, output_path: Path, epochs: int, chunks: int, batch_size: int, model_size: str, init_dir: Path | None) -> None:
    global MODEL_OPTIONS
    MODEL_OPTIONS = (
        ADAPTIVE_MODEL_OPTIONS if model_size == "adaptive"
        else FULL_MODEL_OPTIONS if model_size == "full"
        else SMALL_MODEL_OPTIONS
    )
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    info = UniversalDemuxer.inspect(str(input_path))
    if info.total_frames <= 0:
        raise ValueError("Could not determine the source frame count")
    if abs(info.width / info.height - WIDTH / HEIGHT) > 0.01:
        raise ValueError("This quality preset currently expects a 16:9 source")

    budget = int(input_path.stat().st_size * 0.30)
    work_dir = Path(str(output_path) + ".chunks")
    work_dir.mkdir(parents=True, exist_ok=True)
    audio_path = work_dir / "original_audio.opus"
    if audio_path.exists():
        audio_bytes = audio_path.read_bytes()
    else:
        audio_bytes = extract_original_audio(str(input_path), str(audio_path))
        audio_path.write_bytes(audio_bytes)
    if not audio_bytes:
        raise RuntimeError("Audio extraction failed; refusing to create a silent file")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(2026)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    frames_per_chunk = math.ceil(info.total_frames / chunks)
    parameter_bytes = sum(p.numel() for p in make_model("cpu", frames_per_chunk).parameters())
    predicted_bytes = chunks * (parameter_bytes + 4000) + len(audio_bytes) + 128 + chunks * 40
    print(
        f"Source {info.width}x{info.height}, {info.total_frames} frames, "
        f"{info.fps:.3f} fps; audio {len(audio_bytes):,} bytes",
        flush=True,
    )
    print(f"Budget {budget:,} bytes; estimated output {predicted_bytes:,} bytes", flush=True)
    if predicted_bytes >= budget:
        raise ValueError("Model does not fit the 30% size budget")

    capture = cv2.VideoCapture(str(input_path))
    trained = []
    try:
        for chunk_index in range(chunks):
            frames = []
            for _ in range(frames_per_chunk):
                ok, bgr = capture.read()
                if not ok:
                    break
                resized = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
            if not frames:
                break
            print(f"[Chunk {chunk_index + 1}/{chunks}] {len(frames)} frames", flush=True)
            quantized, measured_psnr = train_chunk(
                np.stack(frames), chunk_index, work_dir, epochs, batch_size, device, init_dir
            )
            trained.append((quantized, measured_psnr, len(frames)))
            del frames
    finally:
        capture.release()

    if len(trained) != chunks:
        raise RuntimeError(f"Decoded only {len(trained)} of {chunks} expected chunks")

    writer = NeuraV2Writer(
        output_path=str(output_path),
        video_meta={
            "width": WIDTH,
            "height": HEIGHT,
            "fps": info.fps,
            "total_duration": info.duration_sec,
        },
        model_config={"hidden_layers": 7, "hidden_features": MODEL_OPTIONS["stem_dim"], "final_activation": "sigmoid"},
        total_chunks=chunks,
        chunk_duration=info.duration_sec / chunks,
        audio_bytes=audio_bytes,
        audio_codec_type=2,
        audio_sample_rate=48000,
        audio_channels=2,
        compress_chunks=True,
    )
    start_frame = 0
    for chunk_index, (quantized, _, frame_count) in enumerate(trained):
        end_frame = start_frame + frame_count
        end_time = info.duration_sec if chunk_index == chunks - 1 else end_frame / info.fps
        writer.append_chunk(
            chunk_idx=chunk_index,
            start_time=start_frame / info.fps,
            end_time=end_time,
            num_frames=frame_count,
            model_or_tensors=quantized,
        )
        start_frame = end_frame
    output_size = writer.finalize()
    print(f"Output {output_size:,} bytes ({output_size / input_path.stat().st_size:.1%} of source)", flush=True)
    print(f"Chunk PSNR at 540p: {[round(item[1], 2) for item in trained]}", flush=True)
    if output_size >= budget:
        raise RuntimeError(f"Output exceeded the 30% budget of {budget:,} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quality-focused neural compression under 30% of the source")
    parser.add_argument("--input", type=Path, default=Path("13 secs test video.mkv"))
    parser.add_argument("--output", type=Path, default=Path("shangchi_13s_quality_full.neura"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--chunks", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model-size", choices=("small", "full", "adaptive"), default="full")
    parser.add_argument("--init-from", type=Path, help="Completed full-model checkpoint directory for adaptive-code fine-tuning")
    args = parser.parse_args()
    chunks = args.chunks if args.chunks is not None else (2 if args.model_size == "full" else 4)
    if args.model_size == "adaptive" and args.chunks is None:
        chunks = 2
    compress(args.input, args.output, args.epochs, chunks, args.batch_size, args.model_size, args.init_from)


if __name__ == "__main__":
    main()
