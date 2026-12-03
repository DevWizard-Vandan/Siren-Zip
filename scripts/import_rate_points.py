"""Import independently computed identical-protocol points without overwriting work."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.benchmark_matched_size import save_json
from scripts.benchmark_rate_sweep import verify_saved
from scripts.verify_hybrid_mvp import file_hash


def run(args):
    original = args.main.resolve()
    helper = args.worker.resolve()
    original_config = json.loads((original / "config.json").read_text())
    helper_config = json.loads((helper / "config.json").read_text())
    if {key: value for key, value in original_config.items() if key != "clips"} != {key: value for key, value in helper_config.items() if key != "clips"}:
        raise ValueError("Independent worker differs from the frozen main protocol")
    report_path = helper / "report.json"
    report = json.loads(report_path.read_text())
    inventory = json.loads(args.inventory.read_text())
    if file_hash(args.inventory) != original_config["inventory_sha256"]:
        raise ValueError("Worker inventory differs from the frozen main study")
    known = {Path(row["file"]).stem: row for row in inventory}
    imported, skipped = [], []
    for row in report["results"]:
        if row["status"] != "evaluated":
            continue
        clip = Path(row["source"]).stem
        source = known[clip]
        fps = Fraction(source["video"]["avg_frame_rate"])
        expected = {"source_sha256": source["sha256"], "source_bytes": source["bytes"],
                    "target_ratio": row["target_ratio"], "target_bytes": int(source["bytes"] * row["target_ratio"]),
                    "codec": row["codec"], "rgb_contract": original_config["rgb_contract"],
                    "geometry": {"width": source["video"]["width"], "height": source["video"]["height"],
                                 "frames": int(source["video"]["nb_read_frames"]), "fps_num": fps.numerator, "fps_den": fps.denominator}}
        if file_hash(Path(row["source"])) != source["sha256"]:
            raise ValueError("Worker source no longer matches frozen input")
        relative = Path(clip) / f"{round(row['target_ratio'] * 100):02d}pct" / row["codec"]
        source_folder, destination = helper / relative, original / relative
        destination.resolve().relative_to(original)
        verify_saved(row, source_folder, expected)
        if (destination / "report.json").exists():
            existing = json.loads((destination / "report.json").read_text())
            verify_saved(existing, destination, expected)
            skipped.append(str(relative))
            continue
        if destination.exists() and any(destination.iterdir()):
            skipped.append(str(relative) + " (main worker already began this point)")
            continue
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "perceptual").mkdir(exist_ok=True)
        for filename in ["per_frame.csv", "perceptual/vmaf_frames.json", "perceptual/perceptual_metrics.json", "perceptual/perceptual_encoder.log"]:
            source_file, destination_file = source_folder / filename, destination / filename
            if source_file.is_file():
                shutil.copyfile(source_file, destination_file)
        copied = {**row, "import_provenance": {"worker_config_sha256": file_hash(helper / "config.json"),
                                               "worker_point_report": str(source_folder / "report.json"),
                                               "worker_point_report_sha256": file_hash(source_folder / "report.json")}}
        verify_saved(copied, destination, expected)
        save_json(destination / "report.json", copied)
        imported.append(str(relative))
    receipt = {"worker_report_sha256": file_hash(report_path), "worker_complete": report["complete"],
               "imported": imported, "retained_existing_main_points": skipped}
    save_json(original / "parallel_import_receipt.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=Path("runs/rate_sweep_2026_10_09"))
    parser.add_argument("--worker", type=Path, default=Path("runs/rate_sweep_tail_2026_10_11"))
    parser.add_argument("--inventory", type=Path, default=Path("runs/project_dataset_2026_10_02/inventory.json"))
    run(parser.parse_args())
