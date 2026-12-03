import argparse, json, sys, traceback
from pathlib import Path
import cv2

sys.path.insert(0, str(Path.cwd()))
from scripts.audit_archive import source_facts
from scripts.benchmark_matched_size import encode_attempt, save_json
from scripts.experiment_segment_allocation import evaluate
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.media_capture import BT709_RGB

cv2.setNumThreads(4)
dataset = Path("datasets/quality_holdout_2026_11_18")
manifest = json.loads((dataset / "manifest.json").read_text())
parser = argparse.ArgumentParser(description="Reproduce the bounded ERI matched-size AV1 comparison from the repository root.")
parser.add_argument("--output-dir", required=True, type=Path)
root = parser.parse_args().output_dir.resolve()
root.mkdir(parents=True, exist_ok=False)
for case, record, cap in zip(("vidyo4", "boxing"), manifest, (2347324, 1486586), strict=True):
    folder = root / case
    folder.mkdir(exist_ok=False)
    source = (dataset / Path(record["reference"]).name).resolve()
    original = (dataset / Path(record["original"]).name).resolve()
    report = {"case": case, "ceiling": cap, "original_bytes": record["original_bytes"], "original_sha256": record["original_sha256"], "reference_sha256": record["reference_sha256"], "trials": [], "status": "running"}
    try:
        if file_hash(source) != record["reference_sha256"] or file_hash(original) != record["original_sha256"] or original.stat().st_size != record["original_bytes"]:
            raise ValueError("Source or reference differs from frozen manifest")
        facts = source_facts(source)
        geometry = facts["video"]
        duration = geometry["frames"] * geometry["fps_den"] / geometry["fps_num"]
        bitrate = int((cap - 2600) * 8 / duration * .998)
        for attempt in range(1, 7):
            work = folder / f"attempt_{attempt}"
            trial = {"attempt": attempt, "bitrate": bitrate, "status": "encoding"}
            report["trials"].append(trial)
            save_json(folder / "report.json", report)
            print(case, attempt, bitrate, flush=True)
            video, details = encode_attempt(source, work, geometry, "av1", bitrate, 4, BT709_RGB)
            trial.update(details, video_bytes=video.stat().st_size, video_sha256=file_hash(video), status="auditing")
            save_json(folder / "report.json", report)
            # Audit overshoots as well, then classify against the recorded experiment ceiling.
            stats = evaluate(source, video, work, facts, b"", sys.maxsize)
            stats["within_2pct_of_ceiling"] = 0 <= cap - stats["bytes"] <= cap / 50
            ratio = stats["bytes"] / record["original_bytes"]
            threshold_pass = stats["psnr_db"] >= 40 and stats["mean_vmaf"] >= 95 and stats["p5_vmaf"] >= 90
            trial.update(stats, source_ratio=ratio, numeric_screen=threshold_pass, eligible_for_viewing=stats["bytes"] <= cap and ratio <= .30 and threshold_pass, status="audited")
            save_json(work / "result.json", trial)
            save_json(folder / "report.json", report)
            print(case, stats["bytes"], stats["psnr_db"], stats["mean_vmaf"], stats["p5_vmaf"], flush=True)
            if stats["within_2pct_of_ceiling"]:
                break
            proposed = max(10000, int(bitrate * (cap - stats["bytes"] + trial["video_bytes"]) / trial["video_bytes"] * .998))
            if proposed == bitrate:
                proposed += -1 if stats["bytes"] > cap else 1
            bitrate = proposed
        report["status"] = "matched" if report["trials"][-1]["within_2pct_of_ceiling"] else "failed_to_match"
    except Exception as error:
        report.update(status="failed", error=str(error))
        traceback.print_exc()
    save_json(folder / "report.json", report)
