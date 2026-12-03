"""Memory-mapped .neura v2/v3 streaming reader with audio extraction."""

from __future__ import annotations

import bisect
import math
import mmap
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from src.container.neura_v2_format import (
    HEADER_V2_SIZE,
    ChunkIndexRecord,
    NeuraV2Header,
    deserialize_index_table,
    deserialize_v2_header,
)
from src.model.quantizer import dequantize_state_dict
from src.model.siren_video import SirenVideo
from src.utils.neura_format import deserialize_payload


class NeuraV2Reader:
    """Memory-mapped reader for legacy and entropy-coded NEU2 containers."""

    def __init__(self, neura_path: str) -> None:
        if not os.path.exists(neura_path):
            raise FileNotFoundError(f".neura 2.0 container not found: {neura_path}")

        self.neura_path = neura_path
        self.file_size = os.path.getsize(neura_path)

        # Open file and memory map for sub-millisecond zero-copy slicing
        self.file_handle = open(neura_path, "rb")
        self.mm = mmap.mmap(self.file_handle.fileno(), 0, access=mmap.ACCESS_READ)

        # 1. Parse 128-byte Header
        header_bytes = self.mm[:HEADER_V2_SIZE]
        self.header: NeuraV2Header = deserialize_v2_header(header_bytes)
        if self.header.version not in (2, 3):
            self.close()
            raise ValueError(f"Unsupported .neura container version: {self.header.version}")

        # 2. Parse Seek Index Table
        index_start = self.header.index_table_offset
        index_end = index_start + self.header.index_table_size
        table_bytes = self.mm[index_start:index_end]
        self.index_records: List[ChunkIndexRecord] = deserialize_index_table(table_bytes, self.header.total_chunks)

        if len(self.index_records) == 0:
            raise ValueError(f"Corrupt .neura 2.0 container: zero chunk index records found in {neura_path}")
        self._chunk_start_times = [record.start_time for record in self.index_records]

    def close(self) -> None:
        """Close memory map and file handle."""
        if hasattr(self, "mm") and self.mm is not None:
            self.mm.close()
        if hasattr(self, "file_handle") and self.file_handle is not None:
            self.file_handle.close()

    def __enter__(self) -> NeuraV2Reader:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def get_audio_payload(self) -> Tuple[bytes, int, int, int]:
        """Extract multiplexed audio payload bytes and format descriptors.

        Returns:
            audio_bytes: Raw binary compressed audio stream (AAC/Opus/MP3).
            audio_codec_type: 0=None, 1=AAC, 2=Opus, 3=MP3, 4=PCM.
            sample_rate: Sample rate (e.g. 48000 Hz).
            channels: Channel count (e.g. 2, 6, 8).
        """
        if self.header.audio_payload_size == 0 or self.header.audio_payload_offset == 0:
            return b"", 0, 48000, 2

        offset = self.header.audio_payload_offset
        size = self.header.audio_payload_size
        audio_bytes = bytes(self.mm[offset : offset + size])
        return audio_bytes, self.header.audio_codec_type, self.header.audio_sample_rate, self.header.audio_channels

    def get_chunk_info(self, chunk_idx: int) -> ChunkIndexRecord:
        """Retrieve metadata record for a specific chunk index."""
        if chunk_idx < 0 or chunk_idx >= len(self.index_records):
            raise IndexError(f"Chunk index {chunk_idx} out of range [0, {len(self.index_records) - 1}]")
        return self.index_records[chunk_idx]

    def _chunk_payload(self, record: ChunkIndexRecord) -> bytes:
        payload = self.mm[record.byte_offset : record.byte_offset + record.byte_size]
        if self.header.version == 3:
            import zstandard as zstd

            payload = zstd.ZstdDecompressor().decompress(payload, max_output_size=512 * 1024 * 1024)
        return payload

    def locate_chunk_and_local_time(self, t_global: float) -> Tuple[int, ChunkIndexRecord, float]:
        """Locate active chunk index and compute local normalized coordinate t_local in [-1.0, 1.0]."""
        t_clamped = max(0.0, min(float(self.header.total_duration), float(t_global)))
        # Boundaries belong to the next chunk. Inclusive end checks previously
        # repeated the last frame of one chunk at the first frame of the next.
        # The index stores float32 times, so an exact frame time computed from
        # the header FPS can fall a few microseconds below a chunk start.
        candidate_idx = max(0, bisect.bisect_right(self._chunk_start_times, t_clamped + 1e-5) - 1)
        record = self.index_records[candidate_idx]

        dt = max(1e-6, record.end_time - record.start_time)
        norm_factor = (t_clamped - record.start_time) / dt
        t_local = float(max(-1.0, min(1.0, -1.0 + 2.0 * norm_factor)))

        return candidate_idx, record, t_local

    def load_chunk_state_dict(
        self,
        chunk_idx: int,
        device: Union[str, torch.device] = "cuda",
    ) -> Dict[str, torch.Tensor]:
        """Zero-copy slice payload from mmap and dequantize INT8 weights into GPU state_dict in <1ms."""
        state_dict, _ = self.load_chunk_state_dict_and_residual(chunk_idx, device=device)
        return state_dict

    def load_chunk_state_dict_and_residual(
        self,
        chunk_idx: int,
        device: Union[str, torch.device] = "cuda",
    ) -> Tuple[Dict[str, torch.Tensor], bytes]:
        """Load quantized state dict and optional lossless residual stream."""
        from src.utils.neura_format import deserialize_payload_with_residual
        rec = self.get_chunk_info(chunk_idx)
        payload_bytes = self._chunk_payload(rec)

        quantized_tensors, residual_bytes = deserialize_payload_with_residual(
            payload_bytes, self.header.num_tensors_per_chunk
        )
        torch_device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        state_dict = dequantize_state_dict(quantized_tensors, torch_device)
        return state_dict, residual_bytes

    def create_model_shell(self, device: Union[str, torch.device] = "cuda") -> nn.Module:
        """Create single preallocated GPU model shell ready for instantaneous weight swapping."""
        torch_device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        
        shapes: Dict[str, Tuple[int, ...]] = {}
        if len(self.index_records) > 0:
            rec = self.index_records[0]
            payload_bytes = self._chunk_payload(rec)
            quantized_tensors = deserialize_payload(payload_bytes, self.header.num_tensors_per_chunk)
            shapes = {q.name: q.shape for q in quantized_tensors}

        if "temporal_embed.weight" in shapes:
            from src.model.conv_siren_video import ConvSIRENVideo, FastConvSiren45x80
            num_frames, latent_dim = shapes["temporal_embed.weight"]
            stem_w = shapes.get("stem.weight", (8640, 32))
            if stem_w[0] == 460800:
                model = FastConvSiren45x80(
                    num_frames=num_frames,
                    latent_dim=latent_dim,
                    hidden=128,
                    target_height=self.header.native_height,
                    target_width=self.header.native_width,
                )
            else:
                model = ConvSIRENVideo(
                    num_frames=num_frames,
                    latent_dim=latent_dim,
                    stem_dim=192,
                    target_height=self.header.native_height,
                    target_width=self.header.native_width,
                )
        elif "stem_mlp.0.weight" in shapes or any("decoder" in k for k in shapes):
            from src.model.perceptual_nerv import PerceptualNeRVVideo
            num_freqs = 12
            frame_code_shape = shapes.get("frame_codes.weight")
            frame_code_dim = frame_code_shape[1] if frame_code_shape else 0
            if "stem_mlp.0.weight" in shapes:
                in_dim = shapes["stem_mlp.0.weight"][1]
                num_freqs = max(1, (in_dim - frame_code_dim - 1) // 2)

            mlp_dim1 = shapes.get("stem_mlp.0.weight", (256, 25))[0]
            mlp_dim2 = shapes.get("stem_mlp.2.weight", (512, 256))[0]

            stem_w = shapes.get("stem_mlp.4.weight", (11520, 512))
            stem_dim = stem_w[0] // 45

            decoder_keys = sorted(
                [k for k in shapes if k.startswith("decoder.") and k.endswith(".conv.weight")],
                key=lambda x: int(x.split(".")[1]),
            )
            if decoder_keys and (stem_dim < 256 or mlp_dim1 != 256 or mlp_dim2 != 512):
                channels = [stem_dim] + [shapes[k][0] // 4 for k in decoder_keys]
                model = PerceptualNeRVVideo(
                    num_freqs=num_freqs,
                    stem_dim=stem_dim,
                    target_height=self.header.native_height,
                    target_width=self.header.native_width,
                    color_space="rgb",
                    channels=channels,
                    mlp_dims=(mlp_dim1, mlp_dim2),
                    num_frames=frame_code_shape[0] if frame_code_shape else None,
                    frame_code_dim=frame_code_dim,
                )
            else:
                model = PerceptualNeRVVideo(
                    num_freqs=num_freqs,
                    stem_dim=stem_dim,
                    target_height=self.header.native_height,
                    target_width=self.header.native_width,
                    color_space="oklab",
                )
        elif "hash_grid.embeddings.0" in shapes or any("hash_grid" in k for k in shapes):
            from src.model.hash_siren_video import HashSirenVideo
            embed_tensors = [q for q in quantized_tensors if "hash_grid.embeddings" in q.name]
            n_levels = len(embed_tensors) if embed_tensors else 12
            table_len = embed_tensors[0].shape[0] if embed_tensors else 65536
            log2_hashmap_size = int(round(math.log2(table_len)))
            model = HashSirenVideo(
                n_levels=n_levels,
                n_features_per_level=2,
                log2_hashmap_size=log2_hashmap_size,
                hidden_features=self.header.hidden_features,
                hidden_layers=self.header.hidden_layers,
                out_features=3,
            )
        elif "net.0.linear.weight" in shapes:
            from src.model.siren_video import SirenVideo
            out_f, in_f = shapes["net.0.linear.weight"]
            layers = len([k for k in shapes if k.startswith("net.") and k.endswith(".linear.weight")]) - 1
            model = SirenVideo(
                in_features=in_f,
                hidden_features=out_f,
                hidden_layers=layers,
                out_features=3,
                omega_xy=self.header.omega_xy,
                omega_t=self.header.omega_t,
                omega_0_hidden=self.header.omega_0_hidden,
                final_activation=self.header.final_activation,
            )
        else:
            from src.model.siren_video import SirenVideo
            model = SirenVideo(
                in_features=3,
                hidden_features=self.header.hidden_features,
                hidden_layers=self.header.hidden_layers,
                out_features=3,
                omega_xy=self.header.omega_xy,
                omega_t=self.header.omega_t,
                omega_0_hidden=self.header.omega_0_hidden,
                final_activation=self.header.final_activation,
            )

        model.to(torch_device)
        model.eval()
        return model
