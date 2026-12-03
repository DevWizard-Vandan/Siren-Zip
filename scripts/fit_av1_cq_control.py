"""Refine the feasible whole-clip NVENC CQ control from the frozen segment grid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.audit_archive import source_facts
from scripts.benchmark_matched_size import save_json
from scripts.experiment_segment_allocation import FRAMING_RESERVE, encode, evaluate
from scripts.verify_hybrid_mvp import file_hash


def run(experiment, aac):
    experiment = experiment.resolve()
    config = json.loads((experiment / "config.json").read_text())
    source = Path(config["source"]["path"])
    facts = source_facts(source)
    if facts != config["source"]:
        raise ValueError("Source facts differ from the frozen experiment")
    audio = aac.read_bytes() if aac else b""
    if bool(audio) != bool(facts["audio_tracks"]):
        raise ValueError("Provide the identical copied AAC payload for audio-bearing input")
    ceiling = config["ceiling"]
    allowance = ceiling - len(audio) - FRAMING_RESERVE
    whole = experiment / "whole"
    trials = json.loads((whole / "attempts.json").read_text())
    final_trial = trials[-1]
    coarse_video = whole / f"cq{final_trial['cq']}.mp4"
    if file_hash(coarse_video) != final_trial["video_sha256"]:
        raise ValueError("The completed fitting control changed")
    destination = experiment / "whole_refined"
    destination.mkdir(exist_ok=False)
    save_json(destination / "config.json", {"reference_config_sha256": file_hash(experiment / "config.json"),
              "runner_sha256": file_hash(Path(__file__)), "coarse_attempts_sha256": file_hash(whole / "attempts.json"),
              "same_encoder_settings": True, "additional_attempt_limit": 8})
    attempts = []
    if final_trial["bytes"] <= allowance:
        if len(trials) < 2 or trials[-2]["bytes"] <= allowance:
            raise ValueError("The coarse control did not bracket the byte ceiling")
        low, high = trials[-2]["cq"], final_trial["cq"]
        best = coarse_video
    else:
        # A source can need a weaker quality setting than the research grid.
        low, high = final_trial["cq"], 63
        best = destination / "cq63.mp4"
        seconds = encode(source, best, high, facts["video"]["fps_num"])
        size = best.stat().st_size
        attempts.append({"cq": high, "bytes": size, "encode_seconds": seconds, "video_sha256": file_hash(best)})
        save_json(destination / "attempts.json", attempts)
        if size > allowance:
            save_json(destination / "result.json", {"status": "no fitting CQ through 63", "highest_cq_mp4_bytes": size})
            print(f"CQ 63 video remains above the {allowance:,}-byte video allowance")
            return
    for index in range(8):
        cq = round((low + high) / 2, 3)
        video = destination / f"trial_{index + 1}.mp4"
        seconds = encode(source, video, cq, facts["video"]["fps_num"])
        size = video.stat().st_size
        attempts.append({"cq": cq, "bytes": size, "encode_seconds": seconds, "video_sha256": file_hash(video)})
        save_json(destination / "attempts.json", attempts)
        if size > allowance:
            low = cq
        else:
            high = cq
            if size > best.stat().st_size:
                best = video
            if allowance - size <= ceiling / 100:
                break
    summary = evaluate(source, best, destination, facts, audio, ceiling)
    save_json(destination / "result.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--aac", type=Path)
    args = parser.parse_args()
    run(args.experiment, args.aac)
