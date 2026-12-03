"""Export verified neural/conventional curves with explicit model accounting."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator
from scripts.benchmark_matched_size import save_json
from scripts.verify_hybrid_mvp import file_hash


def run(args):
    neural = json.loads(args.neural.read_text())
    controls = json.loads(args.controls.read_text())
    if not neural["complete"] or not controls["complete"]:
        raise ValueError("Finish full neural and conventional audits first")
    folder = args.neural.parent / "summary"
    folder.mkdir(exist_ok=True)
    rows = []
    for row in neural["results"]:
        if not row["full_source_clip"]:
            raise ValueError("Partial-clip neural smoke results cannot enter complete-source curves")
        bundle = Path(row["payload_bundle"])
        if (file_hash(bundle) != row["payload_bundle_sha256"]
                or file_hash(bundle.parent / "vmaf_frames.json") != row["vmaf_frame_log_sha256"]
                or file_hash(bundle.parent / "per_frame.csv") != row["per_frame_csv_sha256"]):
            raise ValueError("Neural evidence changed")
        if not row["audio_identical"]:
            raise ValueError("Neural payload audio differs from source")
        rows.append({"clip": Path(row["source"]).stem, "qp": row["qp"], "frames": row["frames"],
                     "source_bytes": row["source_bytes"], "neural_bitstream_bytes": row["stream_bytes"],
                     "payload_bytes_excluding_models": row["payload_bundle_bytes"],
                     "payload_percent_excluding_models": row["payload_source_ratio_excluding_models"] * 100,
                     "required_model_bytes": row["required_checkpoint_bytes"],
                     "standalone_lower_bound_bytes": row["standalone_lower_bound_bytes"],
                     "standalone_lower_bound_percent": row["standalone_lower_bound_source_ratio"] * 100,
                     "native_rgb_psnr_db": row["global_native_rgb_psnr_db"], "vmaf": row["vmaf_mean"],
                     "float_ssim": row["float_ssim_mean"], "audio_identical": True})
    with (folder / "neural_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    clips = sorted({row["clip"] for row in rows})
    for metric, label, filename in [("native_rgb_psnr_db", "Pooled native BT.709 RGB PSNR (dB)", "comparison_psnr"),
                                    ("vmaf", "Mean reconstructed-RGB VMAF", "comparison_vmaf")]:
        fig, axes = plt.subplots(3, 2, figsize=(12, 12))
        for axis, clip in zip(axes.flat, clips):
            for codec, color, marker in [("av1", "#146bba", "o"), ("hevc", "#d46921", "s")]:
                selected = sorted([row for row in controls["results"] if Path(row["source"]).stem == clip and row["status"] == "evaluated" and row["codec"] == codec], key=lambda row: row["bytes"])
                scores = [row["quality"]["base_native"]["global_rgb_psnr_db"] if metric == "native_rgb_psnr_db" else row["perceptual"]["vmaf_mean"] for row in selected]
                axis.plot([row["source_size_ratio"] * 100 for row in selected], scores, color=color, marker=marker, label=codec.upper())
            selected = sorted([row for row in rows if row["clip"] == clip], key=lambda row: row["payload_bytes_excluding_models"])
            axis.plot([row["payload_percent_excluding_models"] for row in selected], [row[metric] for row in selected],
                      color="#744bb8", marker="^", label="DCVC-RT payload; model files excluded")
            axis.axvline(30, color="#555555", alpha=.4, linestyle=":")
            axis.set_xscale("log")
            lower, upper = axis.get_xlim()
            ticks = [value for value in (2, 5, 10, 20, 30, 40, 50, 60, 100) if lower <= value <= upper]
            axis.set_xticks(ticks, labels=[str(value) for value in ticks])
            axis.xaxis.set_minor_locator(NullLocator())
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.set_title(clip.replace("_", " "))
            axis.set_xlabel("Actual bytes / source (%) — logarithmic scale")
            axis.set_ylabel(label)
            axis.grid(alpha=.25)
            axis.legend(fontsize=8)
        for axis in list(axes.flat)[len(clips):]:
            axis.axis("off")
            axis.text(0, .9, "Native 1080p SDR, exact copied AAC\nActual payload/container bytes shown\nDCVC-RT: four original QP settings\nModels required: 265,663,315 bytes\nModels excluded ONLY in these coding curves\nStandalone accounting is in the table\nNo matched-rate or BD-rate claim", fontsize=11, va="top")
        fig.suptitle("Established neural baseline vs conventional coding payloads\nDCVC-RT model dependencies excluded from curves, reported separately", fontsize=14, y=.995)
        fig.tight_layout(rect=(0, 0, 1, .94), h_pad=2, w_pad=1.5)
        fig.savefig(folder / f"{filename}.png", dpi=160, bbox_inches="tight")
        fig.savefig(folder / f"{filename}.pdf", bbox_inches="tight")
        plt.close(fig)
    model_bytes = neural["required_checkpoint_bytes"]
    source_total = sum(next(row["source_bytes"] for row in rows if row["clip"] == clip) for clip in clips)
    collection = []
    for qp in sorted({row["qp"] for row in rows}):
        selected = [row for row in rows if row["qp"] == qp]
        if len(selected) != len(clips):
            raise ValueError("Neural curve is missing a source/QP point")
        size = model_bytes + sum(row["payload_bytes_excluding_models"] for row in selected)
        collection.append({"qp": qp, "unique_source_bytes": source_total, "shared_models_counted_once_bytes": model_bytes,
                           "collection_lower_bound_bytes": size, "collection_lower_bound_source_ratio": size / source_total})
    summary = {"neural_report_sha256": file_hash(args.neural), "control_report_sha256": file_hash(args.controls),
               "rows": rows, "collection_accounting": collection, "native_neural_frame_comparisons": sum(row["frames"] for row in rows),
               "limitations": ["Adapted PyTorch fallback, not published speed setup", "Coding curves exclude neural model files by explicit label",
                               "Standalone/collection lower bounds count the supplied model representation; not optimally packed weights",
                               "Different codec prediction/GOP configurations; actual rates differ", "Five development clips; no subjective or novelty claim"]}
    offline = args.neural.parent / "offline_decode_check.json"
    offline_note = "A separate source-free decoding check was not supplied for this execution."
    if offline.exists():
        check = json.loads(offline.read_text())
        if not check["identical_to_audited_output"] or check["original_source_opened"]:
            raise ValueError("Source-free decoder verification failed")
        summary["offline_decode_check_sha256"] = file_hash(offline)
        offline_note = (f"A separate source-free check re-decoded all {check['frames']} recorded frames from the payload and required models with the exact same reconstructed YUV hash. "
                        "The original video was not opened. This verifies source independence for that reference case; it does not make the external-model payload standalone or certify player performance. "
                        "The receipt is `offline_decode_check.json`.")
    save_json(folder / "summary.json", summary)
    lines = ["# Established neural baseline results — October 9 study", "", "The study started October 9, 2026 and resumed after interruption on October 11. Complete-point hashes were verified and partial outputs preserved before recovery. Dated recovery receipts are retained with the results.", "", "DCVC-RT from the pinned authors' implementation was run with real bitstream writing and re-decoding on all five supported native SDR clips at four QP settings. The source and supplied model hashes, adapted runtime, and coding settings are in [the frozen protocol](../protocols/DCVC_BASELINE_PROTOCOL_2026_10_09.md).", "",
             f"Independent audits cover **{summary['native_neural_frame_comparisons']:,} decoded frames** with pooled native BT.709 RGB PSNR and full reconstructed-RGB VMAF/float-SSIM logs. Every payload bundle copies identical decoded source AAC samples. Upstream weighted-YUV/float scores are kept separately.", "",
             "## Actual rates and native quality", "", "Payloads below exclude the two shared model files and therefore are **not standalone archival sizes**. They include actual video bits, copied AAC and ZIP metadata. Both model files total 265,663,315 bytes and are counted in the separate standalone/collection lower bounds.", "",
             "| Clip | QP | Neural bitstream bytes | Payload/source, models excluded | Native RGB PSNR dB | VMAF | Float SSIM |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['clip']} | {row['qp']} | {row['neural_bitstream_bytes']:,} | {row['payload_percent_excluding_models']:.4f}% | {row['native_rgb_psnr_db']:.4f} | {row['vmaf']:.4f} | {row['float_ssim']:.6f} |")
    lines += ["", "## Standalone and shared-model storage", "", "The dependency-backed payload ZIP requires the author's decoder and both external models. It is not a current GUI-playable `.neura` archive. For the provided checkpoint representation, payload bytes plus 265,663,315 model bytes is a conservative standalone lower bound, before any model-member framing. This lower bound exceeds the 30% source allowance on every supplied clip/point. It does not prove that all conceivable model representations or longer archives fail.", "",
              "For collection accounting, store each unique model once and one representation of each of the five source clips. Never multiply the source denominator by four merely because four QP versions were tested.", "",
              "| QP used for each clip | Unique original source bytes | Shared models counted once | Collection lower-bound bytes | Lower bound/source |", "|---:|---:|---:|---:|---:|"]
    for row in collection:
        lines.append(f"| {row['qp']} | {source_total:,} | {model_bytes:,} | {row['collection_lower_bound_bytes']:,} | {row['collection_lower_bound_source_ratio']:.2%} |")
    lines += ["", "## How to interpret the comparison", "", "The PNG/PDF figures compare actual coding payloads with native AV1/HEVC complete archives. Neural model files are explicitly excluded in those figures and accounted for above. Curves use actual achieved sizes; QP points need not match conventional targets. No BD-rate, universal codec ranking or matched-byte superiority claim is made.", "",
              "The original source-byte denominator depends on acquisition encoding. These are development clips, not held-out validation. Conventional codecs retain normal prediction/GOP configurations; the neural baseline uses its native low-delay configuration. Metrics include actual uint8 reconstruction and RGB conversion/rounding. Neither VMAF nor a PSNR threshold proves perceptual transparency.", "",
              "The local Python3.11/PyTorch2.5.1 CUDA fallback is an adapted runtime. Published fused-kernel speed claims must not be imported into these results; encoding overlapped other development jobs. HDR and copied-audio-infeasible cases remain recorded in the conventional sweep, not counted as neural successes.", "",
              "## Reproduction and evidence", "", "```powershell", "python scripts/prepare_dcvc_inputs.py", ".runtime/dcvc/Scripts/python.exe scripts/run_dcvc_baseline.py", "python scripts/audit_dcvc_baseline.py", "python scripts/summarize_neural_baseline.py", "```", "",
              "Evidence: `runs/dcvc_native_2026_10_09/` configurations/model hashes, original codec logs, actual bitstreams, decoded YUV hashes, audio hashes, per-frame RGB CSV and VMAF JSON logs. `summary/` contains CSV/JSON accounting and PNG/PDF comparison curves. Input sample identity is documented separately in the native input manifest.", "",
              offline_note, "",
              "The next research step is to use these measured curves to choose one focused Siren-Zip mechanism, then freeze it before held-out evaluation. Reproducing an established codec is a baseline milestone, not an invention claim.", ""]
    (Path(__file__).resolve().parent.parent / "docs/research/results/NEURAL_BASELINE_RESULTS_2026_10_09.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"neural_points": len(rows), "native_frame_comparisons": summary["native_neural_frame_comparisons"], "required_model_bytes": model_bytes}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neural", type=Path, default=Path("runs/dcvc_native_2026_10_09/audit_summary.json"))
    parser.add_argument("--controls", type=Path, default=Path("runs/rate_sweep_2026_10_09/report.json"))
    run(parser.parse_args())
