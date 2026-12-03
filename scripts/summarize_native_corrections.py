"""Export complete native correction measurements without a novelty claim."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.benchmark_matched_size import save_json
from scripts.verify_hybrid_mvp import file_hash


def summarize(folder):
    report_path = folder / "report.json"
    metric_path = folder / "perceptual_summary.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    perceptual = json.loads(metric_path.read_text(encoding="utf-8"))
    quiet_path = folder / "quiet_decode.json"
    quiet = json.loads(quiet_path.read_text(encoding="utf-8"))
    timings = {(row["source"], row["method"]): row for row in quiet["results"]}
    if not report["complete"] or not perceptual["complete"]:
        raise ValueError("Both full-frame batches must finish before summarizing")
    metrics = {(row["source"], row["method"]): row for row in perceptual["results"]}
    results = []
    for row in report["results"]:
        if row["status"] != "evaluated":
            continue
        control = json.loads(Path(row["control_report"]).read_text(encoding="utf-8"))
        sparse = json.loads(Path(row["sparse_report"]).read_text(encoding="utf-8"))
        for audit in (control, sparse):
            if file_hash(Path(audit["archive"])) != audit["archive_sha256"]:
                raise ValueError("Archive changed after evaluation")
        a, b = metrics[row["source"], "av1_native"], metrics[row["source"], "sparse_native"]
        if a["config"]["archive_sha256"] != control["archive_sha256"] or b["config"]["archive_sha256"] != sparse["archive_sha256"]:
            raise ValueError("Perceptual result belongs to a different archive")
        ta, tb = timings[row["source"], "av1_native"], timings[row["source"], "sparse_native"]
        if ta["archive_sha256"] != control["archive_sha256"] or tb["archive_sha256"] != sparse["archive_sha256"]:
            raise ValueError("Quiet timing result belongs to a different archive")
        result = {"clip": Path(row["source"]).stem, "frames": row["geometry"]["frames"],
                  "source_bytes": row["source_bytes"], "ceiling_bytes": row["byte_ceiling"],
                  "av1_540_bytes": row["av1_540_bytes"], "av1_540_native_psnr_db": row["av1_540_native_psnr_db"],
                  "av1_native_bytes": row["av1_native_bytes"], "av1_native_psnr_db": row["av1_native_psnr_db"],
                  "sparse_native_bytes": row["sparse_native_bytes"], "sparse_base_psnr_db": row["sparse_base_psnr_db"],
                  "sparse_corrected_psnr_db": row["sparse_corrected_psnr_db"],
                  "correction_gain_over_own_base_db": row["correction_gain_over_own_base_db"],
                  "correction_gain_over_full_budget_av1_db": row["correction_gain_over_full_budget_av1_db"],
                  "native_resolution_gain_over_540_av1_db": row["av1_native_psnr_db"] - row["av1_540_native_psnr_db"],
                  "av1_native_vmaf": a["vmaf_mean"], "sparse_native_vmaf": b["vmaf_mean"],
                  "vmaf_delta": b["vmaf_mean"] - a["vmaf_mean"],
                  "av1_native_float_ssim": a["float_ssim_mean"], "sparse_native_float_ssim": b["float_ssim_mean"],
                  "residual_bytes": sparse["residual_bytes"], "records": sparse["records"],
                  "av1_decode_mean_ms": ta["modes"]["base"]["mean_ms"],
                  "av1_decode_p95_ms": ta["modes"]["base"]["p95_ms"],
                  "sparse_decode_mean_ms": tb["modes"]["corrected"]["mean_ms"],
                  "sparse_decode_p95_ms": tb["modes"]["corrected"]["p95_ms"],
                  "sparse_fraction_above_16_67ms": tb["modes"]["corrected"]["fraction_above_60fps_deadline"],
                  "audio_identical": row["audio_identical"]}
        results.append(result)
    output = folder / "summary"
    output.mkdir(exist_ok=True)
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    save_json(output / "results.json", {"report_sha256": file_hash(report_path), "metrics_sha256": file_hash(metric_path),
                                      "timing_sha256": file_hash(quiet_path), "results": results,
                                      "unevaluated": [row for row in report["results"] if row["status"] != "evaluated"]})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    labels = ["mixed scenes" if row["clip"] == "03_camera_pan" else row["clip"].split("_", 1)[1].replace("_", " ") for row in results]
    x = np.arange(len(results))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.3), constrained_layout=True)
    for ax, key, title, unit in (
        (axes[0, 0], "native_resolution_gain_over_540_av1_db", "AV1 native 1080p versus enlarged 540p", "Global native RGB PSNR change (dB)"),
        (axes[0, 1], "correction_gain_over_full_budget_av1_db", "Charged correction versus full-budget AV1", "Global native RGB PSNR change (dB)"),
        (axes[1, 0], "vmaf_delta", "Actual correction reconstruction versus AV1", "Mean VMAF change (same RGB protocol)")):
        values = [row[key] for row in results]
        bars = ax.bar(x, values, color=["#287c5d" if value >= 0 else "#c05b43" for value in values])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.axhline(0, color="black", linewidth=.8)
        ax.set_xticks(x, labels, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel(unit, fontsize=9); ax.set_title(title, fontsize=10)
        ax.margins(y=.24)
    ax = axes[1, 1]
    ax.bar(x - .18, [row["av1_decode_p95_ms"] for row in results], width=.36, label="AV1 p95", color="#367bad")
    ax.bar(x + .18, [row["sparse_decode_p95_ms"] for row in results], width=.36, label="Corrected p95", color="#d48936")
    ax.axhline(1000 / 60, linestyle="--", color="black", label="16.67 ms reference")
    ax.set_xticks(x, labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Sequential OpenCV CPU milliseconds per frame", fontsize=9)
    ax.set_title("OpenCV decode + RGB; GUI/audio/display excluded", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle("Five SDR development clips / one ceiling each / exact AAC — achieved bytes differ; no BD-rate or novelty claim", fontsize=10)
    fig.savefig(output / "comparison.png", dpi=180)
    fig.savefig(output / "comparison.pdf")
    plt.close(fig)
    lines = ["# Native correction results — October 2, 2026", "",
             "Full-frame experiment on all five supported SDR clips. The same complete byte ceiling is used for native AV1 and the charged correction candidate; achieved bytes differ and are reported. Both preserve exact decoded AAC samples.", "",
             "The fixed design is in [the protocol](../protocols/NATIVE_CORRECTION_PROTOCOL.md). DCT residual coding and error-based selection are established techniques; this experiment does not establish neural or patent novelty.", "",
             "## Native quality and actual complete bytes", "",
             "| Clip | 540p AV1 native PSNR | Native AV1 bytes | Native AV1 PSNR | Corrected bytes | Corrected PSNR | Delta vs native AV1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in results:
        lines.append(f"| {row['clip']} | {row['av1_540_native_psnr_db']:.3f} | {row['av1_native_bytes']:,} | {row['av1_native_psnr_db']:.3f} | {row['sparse_native_bytes']:,} | {row['sparse_corrected_psnr_db']:.3f} | {row['correction_gain_over_full_budget_av1_db']:+.3f} |")
    psnr_wins = sum(row["correction_gain_over_full_budget_av1_db"] > 0 for row in results)
    vmaf_wins = sum(row["vmaf_delta"] > 0 for row in results)
    lines += ["", "PSNR is global RGB PSNR at 1920×1080, over every source frame. The legacy OpenCV RGB matrix is explicitly documented in the protocol. This is not a source-equivalent-quality or exact matched-rate claim.", "",
              "## Actual reconstruction perceptual metrics", "",
              "| Clip | Native AV1 VMAF | Corrected VMAF | VMAF delta | Native AV1 float SSIM | Corrected float SSIM |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in results:
        lines.append(f"| {row['clip']} | {row['av1_native_vmaf']:.3f} | {row['sparse_native_vmaf']:.3f} | {row['vmaf_delta']:+.3f} | {row['av1_native_float_ssim']:.6f} | {row['sparse_native_float_ssim']:.6f} |")
    lines += ["", "These metrics include actual stored corrections, not just the base MP4. Both candidates share the compatibility-RGB inverse-matrix path. Compare within this protocol, not directly with the earlier base-YUV VMAF table. The first face-only schema-1 metric trial remains in `av1_native/perceptual/`; it used a different inverse matrix and is superseded by `perceptual_compatibility_rgb/`.", "",
              "## Decision", "",
              f"The corrected configuration scores higher than full-budget native AV1 on {psnr_wins}/{len(results)} clips in global RGB PSNR and {vmaf_wins}/{len(results)} in mean VMAF. Its gains over its own reduced-budget base are ablations, not proof of improved compression.", "",
              "Do not promote this fixed 3% spatial correction allocation as the main research contribution without repeatable quality gains that justify both actual bytes and decoding cost. Small positive differences, if any, require closer byte matching and additional rate points. These five clips are development tests, not independent held-out validation.", "",
              "## CPU timing after encoding/metric jobs", "",
              "| Clip | Native AV1 mean / p95 ms | Corrected mean / p95 ms | Corrected frames >16.67 ms |",
              "|---|---:|---:|---:|"]
    for row in results:
        lines.append(f"| {row['clip']} | {row['av1_decode_mean_ms']:.2f} / {row['av1_decode_p95_ms']:.2f} | {row['sparse_decode_mean_ms']:.2f} / {row['sparse_decode_p95_ms']:.2f} | {row['sparse_fraction_above_16_67ms']:.1%} |")
    lines += ["", "Timings use separate sequential OpenCV passes after encoding and metric jobs complete, with five warmup frames excluded. They cover CPU decode/RGB/correction and exclude loading, hashing, GUI, audio and display. OpenCV operations use four requested threads; codec threading is automatic. Desktop load and thermal state are not controlled. These are not four-core, mobile, hardware-decoder or end-to-end 60-fps measurements.", "",
              "## Preserved failure cases", "",
              "The original seven-clip inventory is retained: the 10-bit HLG fine-texture input remains unsupported by this SDR pipeline; the screen clip's exact copied AAC representation still exceeds its 30% whole-file allowance before video is stored. Neither is silently converted or removed to claim universal success.", "",
              "## Evidence and reproduction", "",
              "```powershell", "python scripts/benchmark_native_corrections.py", "python scripts/measure_archive_perceptual.py", "python scripts/measure_native_decode.py", "python scripts/summarize_native_corrections.py", "```", "",
              "View the stronger native faces reference beside its source:", "", "```powershell",
              'python scripts/launch_vlc.py --file "runs/native_corrections_2026_10_02/01_faces_speech/av1_native/01_faces_speech_av1_native.neura" --baseline "project dataset videos/01_faces_speech.mp4"',
              "```", "", "This is a conventional reference with zero correction records, using the updated viewer decoder.", "",
              "Evidence: `runs/native_corrections_2026_10_02/report.json`, `perceptual_summary.json`, `quiet_decode.json`, per-clip archive/frame audit hashes, full VMAF logs, encoder attempts/commands, and software/hardware snapshots. Exportable tables and PNG/PDF figures are in its `summary/` folder.", "",
              "The experimental viewer defaults to the tested PyAV software path; research timings above remain OpenCV. Viewer seek checks for legacy neural, Opus, AAC and silent inputs are saved separately. A decoder-backend comparison has its own frame hashes and scope, and must not be confused with compression novelty.", "",
              "The [updated prior-art map](../PRIOR_ART_UPDATE_2026_10_02.md) includes LCEVC, neural wrappers and recent scalable INR work. Further implementation should target a specific mechanism with a measurable advantage, rather than a new extension or generic progressive decoding.", ""]
    viewer_path = folder / "viewer_decoder_benchmark.json"
    if viewer_path.exists():
        viewer = json.loads(viewer_path.read_text(encoding="utf-8"))
        if not viewer["identical_reconstructed_rgb"] or file_hash(Path(viewer["archive"])) != viewer["archive_sha256"]:
            raise ValueError("Viewer benchmark archive or reconstruction changed")
        lines += ["## Tested viewer decoder improvement", "",
                  "A separate complete 360-frame test on the corrected native faces archive compares the earlier OpenCV viewer path with PyAV/libdav1d. The reconstructed RGB hashes match exactly. The first five frames and hashing are excluded from timing.", "",
                  "| Software path | Requested codec threads | Mean ms | p95 ms | Average throughput |",
                  "|---|---:|---:|---:|---:|"]
        for timed in viewer["results"]:
            lines.append(f"| {timed['backend']} / {timed['codec']} | {timed['codec_thread_setting']} | {timed['mean_ms']:.2f} | {timed['p95_ms']:.2f} | {timed['throughput_fps']:.1f} fps |")
        lines += ["", "This is an improvement to software decoding on this named laptop configuration, with different decoder builds/thread settings. It does not change archive size or compression quality, and is not a new codec or a 60-fps player certification. Full GUI, paired-source decoding, audio and presentation are excluded. The profiles retain the explicitly documented compatibility RGB matrix; true color-managed rendering remains future work.", ""]
    document = Path(__file__).resolve().parent.parent / "docs/research/results/NATIVE_CORRECTION_RESULTS_2026_10_02.md"
    document.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"clips": len(results), "frames_per_method": sum(row["frames"] for row in results),
                      "correction_psnr_wins": psnr_wins, "correction_vmaf_wins": vmaf_wins,
                      "document": str(document), "summary": str(output)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/native_corrections_2026_10_02"))
    summarize(parser.parse_args().directory.resolve())
