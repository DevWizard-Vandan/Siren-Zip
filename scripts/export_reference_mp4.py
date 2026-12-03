"""Export an audited conventional BT.709 .neura reconstruction as an MP4."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import BadZipFile

import av

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.hybrid.media_capture import BT709_RGB
from src.hybrid.sparse_residual import SparseReader


def stream_signature(path, kind):
    with av.open(str(path)) as container:
        tracks = [stream for stream in container.streams if stream.type == kind]
        if len(tracks) != 1:
            raise ValueError(f"Expected one {kind} track in {path.name}")
        stream = tracks[0]
        start = stream.start_time
        if start is None or stream.time_base is None:
            raise ValueError(f"Missing {kind} clock in {path.name}")
        clock = stream.time_base
        codec = stream.codec_context
        digest = hashlib.sha256(codec.extradata or b"")
        if kind == "video":
            signal = (codec.width, codec.height, codec.pix_fmt, str(codec.sample_aspect_ratio),
                      codec.colorspace, codec.color_range, codec.color_primaries, codec.color_trc)
            digest.update(json.dumps(signal).encode("ascii"))
        packets = 0
        for packet in container.demux(stream):
            if not packet.size:
                continue
            if packet.pts is None or packet.dts is None or packet.duration is None:
                raise ValueError(f"Missing {kind} packet timing in {path.name}")
            pts, dts = (packet.pts - start) * clock, (packet.dts - start) * clock
            digest.update(f"{packet.size}:{pts}:{dts}:{packet.duration * clock};".encode("ascii"))
            digest.update(bytes(packet))
            packets += 1
        if not packets:
            raise ValueError(f"Empty {kind} track in {path.name}")
        return start * clock, clock, codec.name, packets, digest.hexdigest()


def pcm_digest(path):
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-c:a", "pcm_f32le", "-f", "hash", "-hash", "sha256", "-",
    ], text=True).strip()


def export(archive, destination):
    if destination.suffix.lower() != ".mp4" or destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new .mp4 destination")
    with SparseReader(archive) as reader:
        if reader.rgb_contract != BT709_RGB or len(reader.records) or reader.filter_coefficients is not None:
            raise ValueError("Exact MP4 export requires a conventional BT.709 archive without corrections")
        if reader.manifest["audio_codec"] not in {"none", "aac-m4a-copy"}:
            raise ValueError("Exact MP4 export supports silent archives and copied AAC")

        video = stream_signature(reader.base_path, "video")
        offset = reader.video_start - video[0]
        timescale = math.lcm(video[1].denominator, reader.video_start.denominator)
        if timescale > 2_147_483_647:
            raise ValueError("MP4 timescale cannot represent the archive clock")

        command = ["ffmpeg", "-v", "error", "-n", "-copyts", "-i", str(reader.base_path)]
        audio = None
        if reader.audio_path is not None:
            audio = stream_signature(reader.audio_path, "audio")
            if audio[0] != 0 or audio[2] != "aac":
                raise ValueError("Copied AAC must start at zero")
            command += ["-i", str(reader.audio_path)]
        command += ["-map", "0:v:0"]
        if audio is not None:
            command += ["-map", "1:a:0"]
        if offset:
            # Shift in a common clock. Input offsets can round to the old clock.
            scale = int(video[1] * timescale)
            ticks = int(offset * timescale)
            command += ["-bsf:v", f"setts=pts=PTS*{scale}+({ticks}):dts=DTS*{scale}+({ticks})"
                                  f":duration=DURATION*{scale}:time_base=1/{timescale}"]
        command += ["-c", "copy", "-avoid_negative_ts", "disabled",
                    "-video_track_timescale", str(timescale), "-movie_timescale", str(timescale),
                    "-movflags", "+faststart"]
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".siren-export-") as scratch:
            candidate = Path(scratch) / "verified.mp4"
            subprocess.run([*command, str(candidate)], check=True)
            output_video = stream_signature(candidate, "video")
            if output_video[0] != reader.video_start or output_video[2:] != video[2:]:
                raise ValueError("MP4 video packets or timing differ from the archive reconstruction")
            audio_digest = None
            if audio is not None:
                output_audio = stream_signature(candidate, "audio")
                audio_digest = pcm_digest(candidate)
                if (output_audio[0] != 0 or output_audio[2:] != audio[2:]
                        or audio_digest != pcm_digest(reader.audio_path)):
                    raise ValueError("MP4 audio samples or timing differ from the archive")
            # Publish only after verification, with atomic no-overwrite behavior.
            if os.name == "nt":
                candidate.rename(destination)
            else:
                os.link(candidate, destination)
    return {"file": str(destination), "file_bytes": destination.stat().st_size,
            "video_start": str(output_video[0]), "video_packets": output_video[3],
            "video_packet_and_clock_sha256": output_video[4], "decoded_audio": audio_digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        report = export(args.archive.resolve(strict=True), args.output.absolute())
    except (OSError, ValueError, BadZipFile, av.FFmpegError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"MP4 export failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
