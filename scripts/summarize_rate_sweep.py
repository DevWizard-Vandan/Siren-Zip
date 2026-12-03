"""Verify completed native rate points and export tables and actual-rate curves."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.benchmark_matched_size import save_json
from scripts.verify_hybrid_mvp import file_hash


def summarize(report_path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report["complete"]:
        raise ValueError("Finish all requested rate points before final summarization")
    folder = report_path.parent / "summary"
    folder.mkdir(exist_ok=True)
    rows = []
    for row in report["results"]:
        result = {"clip": Path(row["source"]).stem, "codec": row["codec"], "target_percent": row["target_ratio"] * 100,
                  "status": row["status"], "target_bytes": row["target_bytes"], "actual_bytes": row.get("bytes"),
                  "actual_percent": row.get("source_size_ratio", 0) * 100 if "bytes" in row else None,
                  "native_rgb_psnr_db": None, "worst_frame_rgb_psnr_db": None, "vmaf": None, "float_ssim": None,
                  "audio_identical": row.get("audio_identical"), "reason": row.get("reason", row.get("error", ""))}
        if row["status"] == "failed":
            result["reason"] = "Frozen two-pass native codec fitting failed at this ceiling; full error and encoder attempts remain in the report/result folder"
        if row["status"] == "evaluated":
            archive = Path(row["archive"])
            destination = report_path.parent / result["clip"] / f"{round(row['target_ratio'] * 100):02d}pct" / row["codec"]
            if (file_hash(archive) != row["archive_sha256"]
                    or file_hash(destination / "per_frame.csv") != row["per_frame_csv_sha256"]
                    or file_hash(destination / "perceptual/vmaf_frames.json") != row["perceptual"]["frame_log_sha256"]):
                raise ValueError("Rate sweep evidence changed")
            if not row["audio_identical"] or row["bytes"] > row["target_bytes"] or row["frames"] != row["geometry"]["frames"]:
                raise ValueError("Rate point fails frame/audio/byte accounting")
            quality = row["quality"]["base_native"]
            result.update(native_rgb_psnr_db=quality["global_rgb_psnr_db"], worst_frame_rgb_psnr_db=quality["worst_frame_rgb_psnr_db"],
                          vmaf=row["perceptual"]["vmaf_mean"], float_ssim=row["perceptual"]["float_ssim_mean"])
        rows.append(result)
    with (folder / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    clips = sorted({row["clip"] for row in rows if row["status"] == "evaluated"})
    for metric, label, filename in [("native_rgb_psnr_db", "Pooled native BT.709 RGB PSNR (dB)", "psnr_curves"),
                                    ("vmaf", "Mean reconstructed-RGB VMAF", "vmaf_curves")]:
        fig, axes = plt.subplots(3, 2, figsize=(11, 11), constrained_layout=True)
        for axis, clip in zip(axes.flat, clips):
            for codec, color, marker in [("av1", "#146bba", "o"), ("hevc", "#d46921", "s")]:
                selected = sorted((row for row in rows if row["clip"] == clip and row["codec"] == codec and row["status"] == "evaluated"), key=lambda row: row["actual_percent"])
                axis.plot([row["actual_percent"] for row in selected], [row[metric] for row in selected],
                          color=color, marker=marker, label=codec.upper())
            axis.set_title(clip.replace("_", " "))
            axis.set_xlabel("Actual complete archive / compressed source (%)")
            axis.set_ylabel(label)
            axis.grid(alpha=.25)
            axis.legend()
        for axis in list(axes.flat)[len(clips):]:
            axis.axis("off")
            axis.text(0, .8, "Native 1080p SDR, exact copied AAC\nFour requested complete storage ceilings\nActual sizes shown; no padding\nDevelopment inputs; conventional controls\nHDR and audio-budget failures retained", fontsize=11, va="top")
        fig.suptitle("Siren-Zip conventional rate sweep — October 9, 2026", fontsize=15)
        fig.savefig(folder / f"{filename}.png", dpi=160)
        fig.savefig(folder / f"{filename}.pdf")
        plt.close(fig)
    statuses = dict(Counter(row["status"] for row in rows))
    summary = {"source_report_sha256": file_hash(report_path), "statuses": statuses, "rows": rows,
               "frame_comparisons": sum(row["frames"] for row in report["results"] if row["status"] == "evaluated"),
               "limitations": report["limitations"]}
    save_json(folder / "summary.json", summary)
    lines = ["# Native rate-sweep results — October 9 study", "", "Study started October 9, 2026 and resumed after interruption on October 11. Completed points were hash-verified; the partial AV1 attempt remains preserved. Independently computed same-protocol points retain import provenance. Encoding jobs overlapped, so elapsed times are not controlled performance comparisons.", "", "Conventional controls at four complete storage ceilings, using native source geometry and the explicit BT.709 SDR contract. No neural improvement is claimed.", "",
             "Protocol: [frozen settings](../protocols/RATE_SWEEP_PROTOCOL_2026_10_09.md). Every successful file includes exact copied AAC. Curves use actual complete archive bytes, not requested bitrate.", "",
             "## Outcomes", "", f"Requested points: {len(rows)}. Status counts: " + ", ".join(f"{key}: {value}" for key, value in statuses.items()) + ".",
             f"Successful reconstructed-frame comparisons: {summary['frame_comparisons']:,}; the same frames have full RGB-path VMAF/float-SSIM logs.", "",
             "## Full measurements", "", "| Clip | Target | Codec | Actual source % | Complete bytes | RGB PSNR dB | VMAF | Float SSIM |", "|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["status"] == "evaluated":
            lines.append(f"| {row['clip']} | {row['target_percent']:.0f}% | {row['codec']} | {row['actual_percent']:.4f}% | {row['actual_bytes']:,} | {row['native_rgb_psnr_db']:.4f} | {row['vmaf']:.4f} | {row['float_ssim']:.6f} |")
    lines += ["", "## Preserved failures", ""]
    failures = sorted({(row["clip"], row["status"], row["reason"]) for row in rows if row["status"] != "evaluated"})
    lines += [f"- {clip}: **{status}** — {reason}" for clip, status, reason in failures]
    lines += ["", "## Interpretation", "", "These are same-ceiling controls with measured size differences, not exact matched-byte pairs. Consult actual sizes before interpreting small quality differences. RGB conversions include clipping/rounding; compare within this BT.709 protocol. VMAF/SSIM do not establish subjective transparency.", "",
              "The compressed-source acquisition recipe affects source-relative savings. The five supported clips are development inputs, not independent held-out validation. A neural baseline and a newly specified candidate must be compared under the same accounting before a neural advantage can be claimed. No BD-rate or playback-speed claim is made here.", "",
              "## Evidence and reproduction", "", "```powershell", "python scripts/benchmark_rate_sweep.py", "python scripts/summarize_rate_sweep.py", "```", "",
              "Evidence is in `runs/rate_sweep_2026_10_09/`: frozen config, per-point fits/commands/attempts, playable archives, complete RGB frame audits, metric logs and audio hashes. `summary/` contains CSV/JSON tables and PNG/PDF PSNR/VMAF curves.", ""]
    diagnostic_path = report_path.parent.parent / "diagnostic_hevc_dark20_2026_10_11/report.json"
    if diagnostic_path.exists():
        diagnostic = json.loads(diagnostic_path.read_text())
        if file_hash(Path(diagnostic["archive"])) != diagnostic["archive_sha256"]:
            raise ValueError("Exploratory HEVC diagnostic changed")
        lines += ["## Separate exploratory HEVC diagnostic", "",
                  f"The frozen dark-scene 20% HEVC two-pass fit failed. A later constant-QP51 diagnostic fits in {diagnostic['bytes']:,}/{diagnostic['target_bytes']:,} complete bytes with identical decoded AAC, but measures only {diagnostic['quality']['base_native']['global_rgb_psnr_db']:.4f} dB and {diagnostic['perceptual']['vmaf_mean']:.4f} VMAF. "
                  "It is not inserted into the frozen curves or counted as a successful two-pass point. This distinguishes the fitting-path failure from a universal storage impossibility. CRF51 exceeded the ceiling; QP54 was rejected by the build; QP51 completed. Full diagnostic evidence is saved in `runs/diagnostic_hevc_dark20_2026_10_11/`.", ""]
    (Path(__file__).resolve().parent.parent / "docs/research/results/RATE_SWEEP_RESULTS_2026_10_09.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"statuses": statuses, "frame_comparisons": summary["frame_comparisons"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("runs/rate_sweep_2026_10_09/report.json"))
    summarize(parser.parse_args().report.resolve())
