"""Freeze source hashes and complete FFprobe metadata before dataset experiments."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("project dataset videos"))
    parser.add_argument("--output", type=Path, default=Path("runs/project_dataset_2026_10_02/inventory.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Do not overwrite a frozen inventory; use a new --output path")
    rows = []
    for path in sorted(args.sources.glob("*.mp4")):
        metadata = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)], text=True))
        videos = [stream for stream in metadata["streams"] if stream["codec_type"] == "video"]
        if len(videos) != 1:
            raise ValueError(f"Expected one video stream: {path}")
        video = videos[0]
        audio = [stream for stream in metadata["streams"] if stream["codec_type"] == "audio"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        row = {"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest(), "duration": metadata["format"].get("duration"),
               "video": {key: video.get(key) for key in ["codec_name", "width", "height", "pix_fmt", "r_frame_rate", "avg_frame_rate", "nb_read_frames", "start_time", "color_transfer", "color_primaries", "color_space", "side_data_list"]},
               "audio": [{key: item.get(key) for key in ["codec_name", "sample_rate", "channels", "channel_layout", "start_time", "duration"]} for item in audio],
               "ffprobe": metadata, "provenance": "User supplied; acquisition details recorded separately, not inferred from file names"}
        rows.append(row)
        print(f"Inventoried {path.name}: {video['width']}×{video['height']}, {video['pix_fmt']}", flush=True)
    if not rows:
        raise ValueError("No MP4 sources found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
