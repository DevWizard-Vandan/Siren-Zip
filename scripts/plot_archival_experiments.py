"""Plot measured native RGB quality and complete bytes for October 2 experiments."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent.parent
    rows = []
    for label, directory, geometry in [("540p", "matched_size_2026_10_02", "960×540"),
                                        ("1080p", "matched_size_1080_2026_10_02", "1920×1080")]:
        report = json.loads((root / "runs" / directory / "report.json").read_text())
        for control in report["controls"]:
            rows.append({"method": f"{control['codec'].upper()} {label}", "bytes": control["total_bytes"],
                         "psnr_db": report["quality"][control["codec"]]["native"]["global_rgb_psnr_db"], "geometry": geometry})
        if label == "540p":
            rows.append({"method": "Neural hybrid 540p", "bytes": report["hybrid_bytes"],
                         "psnr_db": report["quality"]["hybrid_gated"]["native"]["global_rgb_psnr_db"], "geometry": geometry})
    gate = json.loads((root / "runs/hybrid_native_gate_report.json").read_text())
    # This independent audit uses a nested quality record; its structure is
    # intentionally read by explicit keys rather than mixing mean/global PSNR.
    rows.append({"method": "Neural hybrid / native gate", "bytes": (root / "shangchi_13s_hybrid_native_gate.neura").stat().st_size,
                 "psnr_db": gate["quality"]["gated_native"]["global_rgb_psnr_db"], "geometry": "960×540"})
    residual = json.loads((root / "runs/sparse_residual_2026_10_02/report.json").read_text())
    rows.append({"method": "AV1 540p + sparse correction", "bytes": residual["bytes"],
                 "psnr_db": residual["quality"]["corrected_native"]["global_rgb_psnr_db"], "geometry": "960×540"})
    rows.sort(key=lambda row: row["psnr_db"])
    names = [row["method"] for row in rows]
    fig, (quality, size) = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={"width_ratios": [2, 1]}, constrained_layout=True)
    colors = ["#d78322" if "Neural" in name or "sparse" in name else "#397aa5" for name in names]
    bars = quality.barh(names, [row["psnr_db"] for row in rows], color=colors)
    quality.bar_label(bars, fmt="%.3f", padding=4)
    quality.set_xlim(0, 49)
    quality.set_xlabel("Global RGB PSNR at native 3840×2160 (dB)")
    quality.set_title("All 332 frames; area downsample / bilinear enlargement")
    bars = size.barh(range(len(rows)), [row["bytes"] / 1e6 for row in rows], color=colors)
    size.bar_label(bars, fmt="%.4f", padding=4)
    size.set_yticks(range(len(rows)), [""] * len(rows))
    size.set_xlim(0, 2.7)
    size.axvline(report["hybrid_bytes"] / 1e6, linestyle="--", linewidth=1, color="black", label="2,272,045-byte ceiling")
    size.set_xlabel("Entire archive (decimal MB)")
    size.set_title("Identical source audio included")
    size.legend(loc="lower right", fontsize=8)
    fig.suptitle("One SDR clip / one byte budget — PSNR is not a perceptual-equivalence claim", fontsize=11)
    folder = root / "runs/resolution_sparse_summary_2026_10_02"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "comparison.png", dpi=180)
    fig.savefig(folder / "comparison.pdf")
    plt.close(fig)
    (folder / "table.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
