"""Small spatial residual network for the first hybrid .neura experiment."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MODEL_ID = "depthwise-residual-v1"


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.25 * F.gelu(self.pointwise(F.gelu(self.depthwise(x))))


class ResidualEnhancer(nn.Module):
    """Predict a bounded RGB correction to a decoded base frame.

    Inputs and outputs are gamma-encoded RGB in [0, 1] for this SDR MVP.
    The last layer starts at zero, so an untrained model is an identity pass.
    """

    def __init__(self, channels: int = 32, blocks: int = 3) -> None:
        super().__init__()
        if channels != 32 or blocks != 3:
            raise ValueError("Only the versioned 32-channel, 3-block architecture is supported")
        self.input = nn.Conv2d(3, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.output = nn.Conv2d(channels, 3, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.blocks(F.gelu(self.input(x)))
        return (x + 0.15 * torch.tanh(self.output(features))).clamp(0.0, 1.0)


def frame_to_tensor(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an 8-bit RGB frame")
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).to(
        device=device, dtype=torch.float32
    ) / 255.0


@torch.no_grad()
def enhance_frame(model: ResidualEnhancer, rgb: np.ndarray, device: torch.device) -> np.ndarray:
    prediction = model(frame_to_tensor(rgb, device))
    return (prediction.squeeze(0).permute(1, 2, 0).mul(255).round().byte().cpu().numpy())


def serialize_model(model: ResidualEnhancer) -> bytes:
    arrays = {name: value.detach().cpu().numpy().astype("<f4") for name, value in model.state_dict().items()}
    destination = io.BytesIO()
    np.savez_compressed(destination, **arrays)
    return destination.getvalue()


def load_model(blob: bytes, device: torch.device) -> ResidualEnhancer:
    model = ResidualEnhancer()
    expected = model.state_dict()
    # Check expanded array sizes before NumPy allocates them.
    expected_names = {f"{name}.npy" for name in expected}
    with zipfile.ZipFile(io.BytesIO(blob)) as tensors:
        entries = tensors.infolist()
        if len(entries) != len(expected_names) or {entry.filename for entry in entries} != expected_names:
            raise ValueError("Neural model tensors do not match the declared architecture")
        for entry in entries:
            target = expected[entry.filename[:-4]]
            if entry.file_size > target.numel() * 4 + 1024:
                raise ValueError("Model tensor exceeds architecture size limit")
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        if set(archive.files) != set(expected):
            raise ValueError("Neural model tensors do not match the declared architecture")
        state = {}
        for name, target in expected.items():
            value = archive[name]
            if value.dtype != np.dtype("float32") or value.shape != tuple(target.shape):
                raise ValueError(f"Unexpected shape or type for {name}")
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite model weights in {name}")
            state[name] = torch.from_numpy(value.copy())
    model.load_state_dict(state)
    return model.to(device).eval()
