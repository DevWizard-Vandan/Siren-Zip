"""Cancellable quality-based AV1 export to the existing .neura reference profile."""

from fractions import Fraction
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import av
import numpy as np

from src.hybrid.audio_payload import audio_layout
from src.hybrid.media_capture import BT709_RGB
from src.hybrid.package import _validate_video
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse
from src.hybrid.timeline import timeline_fields


class Cancelled(Exception):
    pass


def hash_file(path, check_cancel):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            check_cancel()
            digest.update(chunk)
    return digest.hexdigest()


def _video_info(path, check_cancel, update, *, output=False):
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) > 1:
            raise ValueError("Export requires one video and at most one audio track.")
        if len(container.streams) != len(container.streams.video) + len(container.streams.audio):
            raise ValueError("This archive profile cannot preserve subtitles or additional streams.")
        video = container.streams.video[0]
        audio = next(iter(container.streams.audio), None)
        audio_format = audio.codec_context.name if audio else "none"
        audio_layout(audio_format)
        rate = video.average_rate
        if rate is None or not 0 < rate <= 120 or video.start_time is None:
            raise ValueError("Export requires a known constant frame rate up to 120 FPS.")
        if video.sample_aspect_ratio not in (None, 0, 1):
            raise ValueError("Export requires square pixels.")
        if not (0 < video.width <= 4096 and 0 < video.height <= 2160
                and video.width % 2 == 0 and video.height % 2 == 0):
            raise ValueError("Export requires even video dimensions up to 4096 × 2160.")
        if video.frames > 1_000_000:
            raise ValueError("Video exceeds the current .neura profile's frame limit.")
        start = video.start_time * video.time_base
        start_origin = Fraction(0)
        if not output:
            start_origin = Fraction(container.start_time or 0, av.time_base)
            if audio is None:
                # PyAV's format start is in microseconds, unlike the exact stream start.
                start_origin = start
        timeline_fields(start - start_origin)
        if audio is not None:
            audio_start = (audio.start_time or 0) * audio.time_base
            # Opus in Matroska can report the first packet after codec delay.
            limit = Fraction(1, 100) if audio_format == "opus" else Fraction(0)
            if abs(audio_start) > limit:
                raise ValueError("This archive profile requires audio anchored at the start.")
        video.codec_context.thread_count = 4
        expected = video.frames or float((container.duration or 0) / av.time_base * rate)
        count = 0
        for frame in container.decode(video):
            check_cancel()
            if count >= 1_000_000:
                raise ValueError("Video exceeds the current .neura profile's frame limit.")
            if frame.rotation or frame.format.name != "yuv420p":
                raise ValueError("Export requires unrotated 8-bit 4:2:0 SDR video.")
            allowed = (1,) if output else (1, 2)
            if (frame.colorspace not in allowed or frame.color_primaries not in allowed
                    or frame.color_trc not in allowed or frame.color_range not in ((1,) if output else (0, 1))):
                raise ValueError("Export supports limited-range BT.709 SDR and untagged 8-bit SDR.")
            if frame.pts is None or abs((frame.pts * frame.time_base - start) * rate - count) > .15:
                raise ValueError("The current .neura export profile requires constant frame timing.")
            count += 1
            if count % 16 == 0 and expected:
                update(min(.99, count / expected))
        geometry = {"width": video.width, "height": video.height, "frames": count,
                    "fps_num": rate.numerator, "fps_den": rate.denominator}
        _validate_video(geometry)
        return geometry, start - start_origin, audio_format


def _ffmpeg(args, work, cancelled, progress=None):
    progress_path = work / "ffmpeg-progress.txt"
    progress_path.unlink(missing_ok=True)
    with (work / "ffmpeg-output.txt").open("w+b") as output, (work / "ffmpeg-error.txt").open("w+b") as log:
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n"]
        if progress is not None:
            command += ["-progress", str(progress_path)]
        with subprocess.Popen(command + args, stdout=output, stderr=log,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            progress_file = None
            try:
                while process.poll() is None:
                    if cancelled.wait(.1):
                        raise Cancelled()
                    if progress is not None and progress_path.exists():
                        if progress_file is None:
                            progress_file = progress_path.open("rb")
                        for line in progress_file:
                            key, _, value = line.strip().partition(b"=")
                            if key == b"out_time_us" and value.lstrip(b"-").isdigit():
                                progress(int(value) / 1_000_000)
            finally:
                if progress_file is not None:
                    progress_file.close()
                if process.poll() is None:
                    process.kill()
                    process.wait()
            log.seek(0, os.SEEK_END)
            log.seek(max(0, log.tell() - 4096))
            message = log.read().decode(errors="replace").strip()
            if process.returncode:
                raise RuntimeError(message or "FFmpeg failed during archive export.")
            output.seek(0)
            return output.read(4096).decode(errors="replace").strip()


def _video_encoder(encoder, quality, speed, video, folder, cancelled):
    if encoder != "software":
        hardware = ["-c:v", "av1_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr",
                    "-cq", str(max(1, quality)), "-b:v", "0", "-multipass", "qres"]
        try:
            _ffmpeg(["-f", "lavfi", "-i", f"color=s={video['width']}x{video['height']}",
                     "-frames:v", "1", *hardware, "-f", "null", "-"], folder, cancelled)
        except RuntimeError as error:
            if encoder == "nvidia":
                raise RuntimeError(f"NVIDIA AV1 encoding is unavailable. Choose Software AV1.\n{error}") from error
        else:
            return "NVIDIA AV1", hardware
    return "Software AV1", ["-c:v", "libaom-av1", "-cpu-used", str(speed), "-row-mt", "1",
                            "-threads", "4", "-crf", str(quality), "-b:v", "0"]


def export_archive(source: Path, destination: Path, quality: int, speed: int, cancelled, progress,
                   *, encoder="software"):
    """Write a verified archive atomically without modifying either input or an existing output."""
    source, destination = source.resolve(), destination.resolve()
    if destination.suffix.lower() != ".neura" or source == destination or destination.exists():
        raise ValueError("Choose a new output filename ending in .neura.")
    if not 0 <= quality <= 63 or not 0 <= speed <= 8:
        raise ValueError("AV1 quality must be 0–63 and speed must be 0–8.")
    if encoder not in ("auto", "nvidia", "software"):
        raise ValueError("Unknown AV1 encoder.")

    def check():
        if cancelled.is_set():
            raise Cancelled()

    before = source.stat()
    progress(0, "Checking source and frame timing")
    video, start, audio_format = _video_info(source, check, lambda f: progress(round(18 * f), "Checking source and frame timing"))
    source_sha = hash_file(source, check)
    duration = video["frames"] * video["fps_den"] / video["fps_num"]
    with tempfile.TemporaryDirectory(prefix=".siren-export-", dir=destination.parent) as temporary:
        folder = Path(temporary)
        audio_name, _ = audio_layout(audio_format)
        audio = b""
        if audio_name:
            progress(19, "Copying and checking audio samples")
            audio = folder / audio_name
            copy_args = ["-i", str(source), "-map", "0:a:0", "-c:a", "copy"]
            hash_args = ["-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "hash", "-hash", "sha256", "-"]
            source_audio_hash = _ffmpeg(["-i", str(source), *hash_args], folder, cancelled)
            _ffmpeg([*copy_args, str(audio)], folder, cancelled)
            copied_audio_hash = _ffmpeg(["-i", str(audio), *hash_args], folder, cancelled)
            if source_audio_hash != copied_audio_hash and audio_format == "opus":
                # Matroska retains discard padding that can be lost when
                # stream-copying an Opus track into Ogg.
                audio_format = "opus-mka"
                audio = folder / audio_layout(audio_format)[0]
                _ffmpeg([*copy_args, str(audio)], folder, cancelled)
                copied_audio_hash = _ffmpeg(["-i", str(audio), *hash_args], folder, cancelled)
            if source_audio_hash != copied_audio_hash or not source_audio_hash.startswith("SHA256="):
                raise ValueError("Copied audio samples differ from the source.")
            if audio.stat().st_size > 500_000_000:
                raise ValueError("Copied audio exceeds the current .neura profile limit.")
        base = folder / "video.mp4"
        progress(22, "Checking encoder availability")
        name, codec_options = _video_encoder(encoder, quality, speed, video, folder, cancelled)
        stage = f"Encoding video with {name}"
        progress(23, stage)
        _ffmpeg(["-i", str(source), "-map", "0:v:0", "-an", "-map_metadata", "-1",
                 "-vf", "setpts=PTS-STARTPTS,setparams=range=limited:color_primaries=bt709:"
                        "color_trc=bt709:colorspace=bt709",
                 *codec_options,
                 "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                 "-enc_time_base", f"{video['fps_den']}/{video['fps_num']}", "-color_range", "tv",
                 "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(base)],
                folder, cancelled, lambda sec: progress(23 + round(62 * min(1, max(0, sec / duration))), stage))
        if base.stat().st_size > 2_000_000_000:
            raise ValueError("Encoded video exceeds the current .neura profile limit.")
        progress(86, "Verifying decoded video")
        result, output_start, _ = _video_info(base, check, lambda f: progress(86 + round(10 * f), "Verifying decoded video"), output=True)
        if result != video or output_start:
            raise ValueError("Encoded video geometry or timing differs from the source.")
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or hash_file(source, check) != source_sha:
            raise ValueError("The source file changed during export.")
        progress(97, "Writing and hashing .neura container")
        candidate = folder / "candidate.neura"
        size = pack_sparse(candidate, base, audio, encode_records(np.empty(0, dtype=RECORD)),
                           video, source_sha, "av1", audio_format=audio_format, rgb_contract=BT709_RGB,
                           video_start=start, check_cancel=check)
        check()
        if os.name == "nt":
            candidate.rename(destination)  # Windows rename fails if the destination exists.
        else:
            os.link(candidate, destination)
    progress(100, "Archive complete")
    return size
