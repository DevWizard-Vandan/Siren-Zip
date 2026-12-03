"""Losslessly entropy-code an existing NEU2 container's neural chunks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.container.neura_v2_reader import NeuraV2Reader
from src.container.neura_v2_writer import NeuraV2Writer
from src.utils.neura_format import deserialize_payload_with_residual


def repack(source: Path, output: Path) -> int:
    if output.exists():
        raise FileExistsError(output)
    with NeuraV2Reader(str(source)) as reader:
        header = reader.header
        audio, codec, sample_rate, channels = reader.get_audio_payload()
        writer = NeuraV2Writer(
            output_path=str(output),
            video_meta={
                "width": header.native_width,
                "height": header.native_height,
                "fps": header.base_fps,
                "total_duration": header.total_duration,
            },
            model_config={
                "hidden_layers": header.hidden_layers,
                "hidden_features": header.hidden_features,
                "omega_xy": header.omega_xy,
                "omega_t": header.omega_t,
                "omega_0_hidden": header.omega_0_hidden,
                "final_activation": header.final_activation,
            },
            total_chunks=header.total_chunks,
            chunk_duration=header.chunk_duration,
            audio_bytes=audio,
            audio_codec_type=codec,
            audio_sample_rate=sample_rate,
            audio_channels=channels,
            color_primaries=header.color_primaries,
            transfer_characteristics=header.transfer_characteristics,
            compress_chunks=True,
        )
        for record in reader.index_records:
            payload = reader._chunk_payload(record)
            quantized, residual = deserialize_payload_with_residual(
                payload, header.num_tensors_per_chunk
            )
            writer.append_chunk(
                record.chunk_idx,
                record.start_time,
                record.end_time,
                record.num_frames,
                quantized,
                residual,
            )
        return writer.finalize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    size = repack(args.source, args.output)
    print(f"{args.output}: {size:,} bytes ({size / args.source.stat().st_size:.2%} of input)")


if __name__ == "__main__":
    main()
