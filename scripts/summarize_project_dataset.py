"""Create traceable tables and scientific figures from completed dataset runs."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent.parent
    tables = {}
    for codec in ("h264", "av1"):
        path = root / f"runs/project_dataset_{codec}_540_2026_10_02/report.json"
        report = json.loads(path.read_text())
        if not report["complete"]:
            raise ValueError("Wait for the complete baseline run before summarizing")
        for row in report["results"]:
            name = Path(row["source"]).stem
            common = tables.setdefault(name, {"clip": name, "source_bytes": row["source_bytes"], "status": row["status"]})
            if row["status"] != "evaluated_conventional_reference":
                common["reason"] = row.get("reason", row.get("error", row["status"]))
                continue
            metrics = json.loads((Path(row["archive"]).parent / "perceptual_metrics.json").read_text())
            common.update({f"{codec}_bytes": row["bytes"], f"{codec}_ratio": row["source_size_ratio"],
                           f"{codec}_native_rgb_psnr_db": row["global_native_rgb_psnr_db"], f"{codec}_vmaf": metrics["vmaf_mean"],
                           f"{codec}_float_ssim": metrics["float_ssim_mean"], f"{codec}_archive_sha256": row["archive_sha256"]})
    output = root / "runs/project_dataset_summary_2026_10_02"
    output.mkdir(exist_ok=True)
    rows = sorted(tables.values(), key=lambda row: row["clip"])
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    (output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    evaluated = [row for row in rows if row["status"] == "evaluated_conventional_reference"]
    labels = [row["clip"].split("_", 1)[1].replace("_", " ") for row in evaluated]
    labels = ["mixed scenes" if label == "camera pan" else label for label in labels]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True)
    for codec, color in [("h264", "#397aa5"), ("av1", "#d78322")]:
        axes[0].plot(labels, [row[f"{codec}_native_rgb_psnr_db"] for row in evaluated], marker="o", color=color, label=codec.upper())
        axes[1].plot(labels, [row[f"{codec}_vmaf"] for row in evaluated], marker="o", color=color, label=codec.upper())
    for axis in axes:
        axis.tick_params(axis="x", labelrotation=25)
        axis.grid(axis="y", alpha=.25)
        axis.legend()
    axes[0].set_ylabel("Global native RGB PSNR (dB)")
    axes[0].set_ylim(0, 50)
    axes[0].set_title("OpenCV RGB / bilinear enlargement")
    axes[1].set_ylabel("Mean VMAF (HD v0.6.1)")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("FFmpeg YUV420 / bilinear enlargement")
    fig.suptitle("Five 15-second SDR clips; 540p bases; whole archives below 30% of frozen sources\n"
                 "Conventional controls only — no neural or source-equivalence claim", fontsize=10)
    fig.savefig(output / "comparison.png", dpi=180)
    fig.savefig(output / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
