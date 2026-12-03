"""The adaptive frame-code model must survive .neura serialization and playback."""

from __future__ import annotations

import pytest
import torch
import zstandard as zstd

from src.container.neura_v2_reader import NeuraV2Reader
from src.container.neura_v2_writer import NeuraV2Writer
from src.model.perceptual_nerv import PerceptualNeRVVideo
from src.streaming.stream_engine import StreamEngine


@pytest.mark.parametrize("compress_chunks", [False, True])
def test_adaptive_model_round_trip(tmp_path, compress_chunks: bool) -> None:
    torch.manual_seed(11)
    model = PerceptualNeRVVideo(
        num_freqs=4,
        stem_dim=8,
        target_height=36,
        target_width=64,
        color_space="rgb",
        channels=[8, 8],
        mlp_dims=(16, 16),
        num_frames=3,
        frame_code_dim=4,
    ).eval()
    path = tmp_path / "adaptive.neura"
    writer = NeuraV2Writer(
        output_path=str(path),
        video_meta={"width": 64, "height": 36, "fps": 24.0, "total_duration": 3 / 24},
        model_config={"hidden_layers": 1, "hidden_features": 8, "final_activation": "sigmoid"},
        total_chunks=1,
        chunk_duration=3 / 24,
        compress_chunks=compress_chunks,
    )
    writer.append_chunk(0, 0.0, 3 / 24, 3, model)
    writer.finalize()

    with NeuraV2Reader(str(path)) as reader:
        assert reader.header.version == (3 if compress_chunks else 2)
        restored = reader.create_model_shell(device="cpu")
        assert isinstance(restored, PerceptualNeRVVideo)
        assert restored.frame_codes is not None
        assert restored.frame_codes.weight.shape == (3, 4)
        restored.load_state_dict(reader.load_chunk_state_dict(0, device="cpu"))
        with torch.no_grad():
            output = restored(torch.tensor([[0.0], [0.5], [1.0]]))
        assert output.shape == (3, 3, 36, 64)
        assert torch.isfinite(output).all()

    engine = StreamEngine(str(path), device="cpu")
    try:
        frame = engine.render_at_time(1 / 24, render_width=64, render_height=36, tone_map_mode="linear")
        assert frame.rgb_numpy.shape == (36, 64, 3)
    finally:
        engine.close()

    if compress_chunks:
        with NeuraV2Reader(str(path)) as reader:
            record = reader.index_records[0]
        with path.open("r+b") as file:
            file.seek(record.byte_offset + record.byte_size // 2)
            original = file.read(1)
            file.seek(record.byte_offset + record.byte_size // 2)
            file.write(bytes([original[0] ^ 0x01]))
        with NeuraV2Reader(str(path)) as reader:
            with pytest.raises(zstd.ZstdError):
                reader.create_model_shell(device="cpu")
