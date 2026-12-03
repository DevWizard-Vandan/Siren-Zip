"""Fetch bounded, losslessly preserved Xiph excerpts for development smoke tests.

These silent raw-source excerpts do not provide a compressed-source denominator
for the project's 30% storage target. Full-sequence evaluation remains required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

CATALOG = {
    "FourPeople": ("FourPeople_1280x720_60.y4m", "faces/conversation", "Public domain, as listed by Xiph"),
    "ducks_take_off": ("ducks_take_off_420_720p50.y4m", "water/fine texture/complex motion", "SVT Multi Format test set; retain source attribution and consult its readme"),
    "park_joy": ("park_joy_420_720p50.y4m", "outdoor texture/moving people", "SVT Multi Format test set; retain source attribution and consult its readme"),
}
PAGE = "https://media.xiph.org/video/derf/"
SVT = PAGE + "vqeg.its.bldrdoc.gov/HDTV/SVT_MultiFormat/SVT_MultiFormat_v10.pdf"


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, frames: int, folder: Path) -> dict:
    filename, category, rights = CATALOG[name]
    url = PAGE + "y4m/" + filename
    output = folder / f"{name}_first{frames}.ffv1.mkv"
    record_path = output.with_suffix(".json")
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["frames"] != frames or record["url"] != url or hash_file(output) != record["file_sha256"]:
            raise ValueError("Cached excerpt differs from its provenance record")
        print(f"{name}: verified cached excerpt", flush=True)
        return record
    if output.exists():
        raise FileExistsError(f"Unverified partial excerpt exists: {output}")
    log_path = output.with_suffix(".log")
    with urllib.request.urlopen(url, timeout=40) as source, log_path.open("wb") as log:
        header = source.readline(1024)
        if not header.startswith(b"YUV4MPEG2 ") or not header.endswith(b"\n"):
            raise ValueError("Invalid Y4M source header")
        fields = {part[:1].decode(): part[1:].decode() for part in header.split()[1:]}
        width, height = int(fields["W"]), int(fields["H"])
        if not fields.get("C", "420").startswith("420") or any(s in fields.get("C", "") for s in ("p10", "p12", "p16")):
            raise ValueError("Only 8-bit planar 4:2:0 is supported by this fetcher")
        if width % 2 or height % 2 or width * height * frames * 3 // 2 > 640_000_000:
            raise ValueError("Excerpt geometry exceeds download bound")
        frame_bytes = width * height * 3 // 2
        command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-n", "-f", "yuv4mpegpipe", "-i", "pipe:0",
                   "-an", "-c:v", "ffv1", "-level", "3", "-slicecrc", "1", "-threads", "4", "-pix_fmt", "yuv420p", str(output)]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
        plane_hash, prefix_hash = hashlib.sha256(), hashlib.sha256(header)
        received = len(header)
        try:
            encoder.stdin.write(header)
            for frame in range(frames):
                marker = source.readline(1024)
                if not marker.startswith(b"FRAME") or not marker.endswith(b"\n"):
                    raise ValueError(f"Missing frame marker at {frame}")
                encoder.stdin.write(marker)
                prefix_hash.update(marker)
                received += len(marker)
                remaining = frame_bytes
                while remaining:
                    block = source.read(min(remaining, 256 * 1024))
                    if not block:
                        raise ValueError(f"Truncated source frame {frame}")
                    encoder.stdin.write(block)
                    plane_hash.update(block)
                    prefix_hash.update(block)
                    remaining -= len(block)
                    received += len(block)
                if frame % 30 == 0:
                    print(f"{name}: fetched {frame + 1}/{frames} frames", flush=True)
            encoder.stdin.close()
            if encoder.wait(timeout=120) != 0:
                raise RuntimeError(f"FFV1 preservation failed; inspect {log_path}")
        except BaseException:
            encoder.kill()
            encoder.wait()
            raise
    # Compare original downloaded planar samples with an independent FFV1 decode.
    decoded = hashlib.sha256()
    decoded_bytes = 0
    with log_path.open("ab") as log:
        decoder = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(output), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"], stdout=subprocess.PIPE, stderr=log)
        for block in iter(lambda: decoder.stdout.read(1024 * 1024), b""):
            decoded.update(block)
            decoded_bytes += len(block)
        decoder.stdout.close()
        if decoder.wait(timeout=120) != 0:
            raise RuntimeError("Independent preservation decode failed")
    if decoded_bytes != frames * frame_bytes or decoded.hexdigest() != plane_hash.hexdigest():
        raise ValueError("Downloaded samples differ from preserved FFV1 samples")
    record = {"name": name, "stage": "development smoke excerpt; not full benchmark evaluation", "category": category,
              "source_page": PAGE, "url": url, "rights_note": rights, "rights_readme": SVT if name != "FourPeople" else PAGE,
              "fetched_utc": datetime.now(timezone.utc).isoformat(), "header": header.decode().strip(),
              "width": width, "height": height, "fps": fields["F"], "frames": frames, "start_frame": 0,
              "audio": "none; no synthetic audio added", "downloaded_prefix_bytes": received,
              "y4m_prefix_sha256": prefix_hash.hexdigest(), "planar_samples_sha256": plane_hash.hexdigest(),
              "lossless_preservation_verified": True, "path": str(output.resolve()), "bytes": output.stat().st_size,
              "file_sha256": hash_file(output), "preservation_command": command,
              "denominator_warning": "FFV1/raw sizes must not be used as proof of 70% savings against an already-compressed source"}
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: {record['bytes']:,} bytes, planar samples verified", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--clips", nargs="+", choices=list(CATALOG), default=list(CATALOG))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/public_smoke_2026_10_02"))
    args = parser.parse_args()
    if not 1 <= args.frames <= 300:
        raise ValueError("Use 1–300 frames for bounded development excerpts")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = [fetch(name, args.frames, args.output_dir) for name in args.clips]
    (args.output_dir / "manifest.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
