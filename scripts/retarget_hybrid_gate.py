"""Re-select hybrid correction frames using verified native-resolution errors.

This is an encoder-side ablation of the gate criterion, not a new learned
codec. Reuses exact video/audio/model payloads and changes only decision bits.
The matched-size evaluator records errors for both choices on every frame.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.verify_hybrid_mvp import file_hash, psnr
from src.hybrid.package import HybridReader, write_package


def retarget(hybrid: Path, experiment: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    report = json.loads((experiment / "report.json").read_text(encoding="utf-8"))
    csv_path = experiment / "per_frame.csv"
    if report["config"]["hybrid_sha256"] != file_hash(hybrid) or report["per_frame_csv_sha256"] != file_hash(csv_path):
        raise ValueError("Archive or per-frame measurements differ from the recorded experiment")
    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with HybridReader(hybrid) as reader:
        video = reader.manifest["video"]
        if len(rows) != video["frames"]:
            raise ValueError("Measurement frame count differs from archive")
        gate = bytearray(math.ceil(len(rows) / 8))
        old_sse, new_sse = 0.0, 0.0
        enabled, changed = 0, 0
        for index, row in enumerate(rows):
            if int(row["frame"]) != index or int(row["gate"]) != int(reader.enhance_at(index)):
                raise ValueError("Measurement frame index or original gate differs")
            base_error = float(row["hybrid_base_ablation_native_sse"])
            enhanced_error = float(row["hybrid_always_native_sse"])
            if any(not math.isfinite(error) or error < 0 for error in (base_error, enhanced_error)):
                raise ValueError("Invalid measured pixel error")
            use = enhanced_error < base_error
            if use:
                gate[index // 8] |= 1 << (index % 8)
            enabled += use
            changed += use != reader.enhance_at(index)
            old_sse += enhanced_error if reader.enhance_at(index) else base_error
            new_sse += min(base_error, enhanced_error)
        size = write_package(output, reader.archive.read("base.mp4"), reader.archive.read("audio.opus"),
                             reader.archive.read("enhancer.npz"), bytes(gate), **video,
                             source_sha256=reader.manifest["source_sha256"])
        geometry = report["native_dimensions"]
        values = geometry["width"] * geometry["height"] * 3 * len(rows)
        result = {"input_sha256": file_hash(hybrid), "output_sha256": file_hash(output),
                  "bytes": size, "source_size_ratio": size / report["source_bytes"],
                  "frames": len(rows), "enhanced_frames": enabled, "changed_decisions": changed,
                  "original_global_native_rgb_psnr_db": psnr(old_sse, values),
                  "predicted_global_native_rgb_psnr_db": psnr(new_sse, values),
                  "scope": "Native RGB squared-error gate; no perceptual or temporal guarantee"}
        output.with_suffix(".gate.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid", type=Path, default=Path("shangchi_13s_hybrid_mvp.neura"))
    parser.add_argument("--experiment", type=Path, default=Path("runs/matched_size_2026_10_02"))
    parser.add_argument("--output", type=Path, default=Path("shangchi_13s_hybrid_native_gate.neura"))
    args = parser.parse_args()
    print(json.dumps(retarget(args.hybrid, args.experiment, args.output), indent=2))


if __name__ == "__main__":
    main()
