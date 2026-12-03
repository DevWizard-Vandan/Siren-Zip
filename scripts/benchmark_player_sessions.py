"""Run the frozen complete-player cases sequentially in fresh processes."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.benchmark_matched_size import save_json
from scripts.verify_hybrid_mvp import file_hash


def run(args):
    heldout = json.loads(Path("runs/heldout_2026_11_12/report.json").read_text())
    if not heldout["complete"]:
        raise ValueError("Finish the unused-source encoder/quality jobs before player timing")
    rates = json.loads(Path("runs/rate_sweep_2026_10_09/report.json").read_text())
    face = next(row for row in rates["results"] if row["codec"] == "av1" and row["target_ratio"] == .20
                and Path(row["source"]).stem == "01_faces_speech")
    cases = [{"name": "faces_av1_cpu", "archive": face["archive"], "device": "cpu"}]
    cases += [{"name": row["name"] + "_av1_cpu", "archive": row["archive"], "device": "cpu"}
              for row in heldout["results"] if row["ratio"] == .20]
    cases += [{"name": "hybrid_" + device, "archive": str(Path("shangchi_13s_hybrid_mvp.neura").resolve()),
               "device": device} for device in ("cuda", "cpu")]
    for case in cases:
        case["archive_sha256"] = file_hash(Path(case["archive"]))
    config = {"protocol_sha256": file_hash(Path("docs/research/protocols/PLAYER_SESSION_PROTOCOL_2026_11_12.md")), "cases": cases,
              "measurement_script_sha256": file_hash(Path("scripts/measure_player_session.py")),
              "player_script_sha256": file_hash(Path("scripts/play_hybrid_mvp.py")), "qt_platform": "offscreen"}
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Player settings changed; use a new output directory")
    save_json(config_path, config)
    results = []
    for case in cases:
        output = folder / f"{case['name']}.json"
        if not output.exists():
            print(f"PLAYER {case['name']}", flush=True)
            with (folder / f"{case['name']}.log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, "scripts/measure_player_session.py", case["archive"],
                                "--device", case["device"], "--output", str(output)], check=True,
                               stdout=log, stderr=subprocess.STDOUT, timeout=150)
        result = json.loads(output.read_text())
        if (not result["complete"] or not result["worker_stopped"]
                or result["archive_sha256"] != case["archive_sha256"] or result["neural_device"] != case["device"]):
            raise ValueError("Saved player session failed or uses different inputs")
        results.append({"name": case["name"], "receipt": str(output), "receipt_sha256": file_hash(output),
                        **{key: value for key, value in result.items() if key not in ("events", "paint_events")}})
        print(f"RESULT {case['name']}: {result['unique_submitted_frames']}/{result['source_frames']} submitted; "
              f"startup {result['script_entry_to_first_submission_ms']:.1f} ms", flush=True)
        save_json(folder / "report.json", {"config": config, "complete": False, "results": results})
    save_json(folder / "report.json", {"config": config, "complete": True, "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/player_sessions_2026_11_12/final"))
    run(parser.parse_args())
