"""Prepare native decoded YUV for the pinned neural baseline, with sample hashes."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import av
from scripts.benchmark_matched_size import save_json
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.media_capture import validate_bt709_frame


def run(args):
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    config = {"schema": 1, "date": "2026-10-09", "inventory_sha256": file_hash(args.inventory), "clips": args.clips,
              "frame_limit": args.frame_limit, "conversion": "native decoded YUV420 samples, no rescaling or rate conversion"}
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Neural input settings changed; use a new output folder")
    save_json(config_path, config)
    results, sequences = [], {}
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    for row in inventory:
        stem = Path(row["file"]).stem
        if stem not in args.clips:
            continue
        source = (args.sources / row["file"]).resolve()
        if file_hash(source) != row["sha256"]:
            raise ValueError("Source differs from frozen inventory")
        video = row["video"]
        if video["pix_fmt"] != "yuv420p" or video.get("color_transfer") != "bt709":
            raise ValueError("Baseline input must be explicitly tagged 8-bit SDR BT.709")
        native_frames = int(video["nb_read_frames"])
        frames = native_frames if args.frame_limit == 0 else min(native_frames, args.frame_limit)
        output = folder / f"{stem}.yuv"
        command = ["ffmpeg", "-v", "error", "-threads", "4", "-n", "-i", str(source), "-map", "0:v:0",
                   "-an", "-sn", "-dn", "-frames:v", str(frames), "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                   "-f", "rawvideo", str(output)]
        if not output.exists():
            subprocess.run(command, check=True)
        expected_size = video["width"] * video["height"] * 3 // 2 * frames
        if output.stat().st_size != expected_size:
            raise ValueError("Prepared YUV has incomplete/excess frame bytes")
        digest = hashlib.sha256()
        with av.open(str(source)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index >= frames:
                    break
                validate_bt709_frame(frame)
                digest.update(frame.to_ndarray(format="yuv420p").tobytes())
        raw_hash = file_hash(output)
        if raw_hash != digest.hexdigest():
            raise ValueError("Independent source decoder samples differ from prepared YUV")
        fps = Fraction(video["avg_frame_rate"])
        result = {"source": str(source), "source_sha256": row["sha256"], "source_bytes": row["bytes"],
                  "raw_path": str(output), "raw_sha256": raw_hash, "raw_bytes": expected_size,
                  "native_width": video["width"], "native_height": video["height"], "frames": frames,
                  "source_frames": native_frames, "fps_num": fps.numerator, "fps_den": fps.denominator,
                  "color": "8-bit limited-range BT.709 YUV420", "all_selected_samples_identical": True,
                  "ffmpeg_command": command, "use": "complete clip" if frames == native_frames else "partial-clip runtime smoke; not rate comparison"}
        results.append(result)
        sequences[output.name] = {"width": video["width"], "height": video["height"], "frames": frames, "intra_period": -1}
        print(f"Prepared {stem}: {frames} native frames, independent YUV hashes identical", flush=True)
    if {Path(row["source"]).stem for row in results} != set(args.clips):
        raise ValueError("Requested clip not found in inventory")
    save_json(folder / "input_manifest.json", {"config": config, "results": results,
              "limitations": "Raw intermediate size is not the storage-savings denominator; use original compressed source bytes"})
    save_json(folder / "test_config.json", {"root_path": str(folder), "test_classes": {"SirenDevelopment": {
              "test": 1, "base_path": ".", "src_type": "yuv420", "sequences": sequences}}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("runs/project_dataset_2026_10_02/inventory.json"))
    parser.add_argument("--sources", type=Path, default=Path("project dataset videos"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/dcvc_native_2026_10_09"))
    parser.add_argument("--clips", nargs="+", default=["01_faces_speech", "02_fast_action", "03_camera_pan", "04_dark_scene", "06_animation"])
    parser.add_argument("--frame-limit", type=int, default=0)
    args = parser.parse_args()
    if args.frame_limit < 0:
        raise ValueError("Frame limit must be zero/all or positive")
    run(args)
