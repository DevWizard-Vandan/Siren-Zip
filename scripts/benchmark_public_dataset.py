"""Video-only raw-reference development controls; budgets are bits per pixel.

Do not report raw/FFV1-to-archive ratios as savings against compressed sources.
"""
import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.benchmark_matched_size import fit_control, save_json
from scripts.benchmark_project_dataset import evaluate
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/public_smoke_2026_10_02/manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/public_smoke_h264_2026_10_02"))
    parser.add_argument("--bits-per-pixel", type=float, default=.05)
    parser.add_argument("--codecs", nargs="+", choices=["h264", "hevc", "av1"], default=["h264"])
    args = parser.parse_args()
    if not 0 < args.bits_per_pixel <= 1:
        raise ValueError("Invalid whole-archive bit budget")
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {"manifest_sha256": file_hash(args.manifest), "bpp": args.bits_per_pixel, "codecs": args.codecs,
              "working": [640, 360], "threads": 4, "tolerance": .01, "schema": 1}
    config_path = args.output_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output directory has different settings")
    save_json(config_path, config)
    results = []
    for row in json.loads(args.manifest.read_text()):
        source = Path(row["path"])
        if file_hash(source) != row["file_sha256"] or row["audio"] != "none; no synthetic audio added":
            raise ValueError("Public source differs from verified silent manifest")
        fps = Fraction(row["fps"].replace(":", "/"))
        geometry = {"width": 640, "height": 360, "frames": row["frames"], "fps_num": fps.numerator, "fps_den": fps.denominator}
        budget = math.floor(args.bits_per_pixel * row["width"] * row["height"] * row["frames"] / 8)
        clip_folder = args.output_dir / row["name"]
        clip_folder.mkdir(exist_ok=True)
        for codec in args.codecs:
            folder = clip_folder / codec
            folder.mkdir(exist_ok=True)
            report_path = folder / "report.json"
            if report_path.exists():
                saved = json.loads(report_path.read_text())
                if file_hash(Path(saved["archive"])) != saved["archive_sha256"] or file_hash(folder / "per_frame.csv") != saved["per_frame_csv_sha256"]:
                    raise ValueError("Saved public result has changed")
                results.append(saved); continue
            print(f"{row['name']}/{codec}: whole-file budget {budget:,} bytes", flush=True)
            control = fit_control(source.resolve(), folder, geometry, codec, b"", row["file_sha256"], budget - 400, .01, 8, 4, audio_format="none")
            archive = folder / f"{row['name']}_{codec}.neura"
            if not archive.exists():
                pack_sparse(archive, Path(control["video_path"]).read_bytes(), b"", encode_records(np.empty(0, dtype=RECORD)),
                            geometry, row["file_sha256"], codec, audio_format="none")
            if archive.stat().st_size > budget:
                raise ValueError("Archive exceeds declared raw-reference bit budget")
            result = {"name": row["name"], "codec": codec, "source_sha256": row["file_sha256"], "geometry": geometry,
                      "archive": str(archive), "archive_sha256": file_hash(archive), "bytes": archive.stat().st_size,
                      "actual_bits_per_native_pixel": archive.stat().st_size * 8 / (row["width"] * row["height"] * row["frames"]),
                      "control_fit": control, **evaluate(source, archive, folder)}
            save_json(report_path, result)
            results.append(result)
            print(f"{row['name']}: {result['global_native_rgb_psnr_db']:.3f} dB native RGB PSNR", flush=True)
    save_json(args.output_dir / "report.json", {"config": config, "results": results,
                 "scope": "Three short raw-reference development excerpts, conventional controls only; not compressed-source storage savings"})


if __name__ == "__main__":
    main()
