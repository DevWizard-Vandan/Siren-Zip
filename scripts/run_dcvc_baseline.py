"""Run the pinned author's actual-stream DCVC-RT test with recorded dependencies.

Uses the local pure-PyTorch fallback. Upstream metrics are YUV/mean-frame
scores; independent native RGB/VMAF evaluation is a separate audit.
"""
import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preserve_incomplete_points(folder, inputs, config, resume_date):
    """Retain completed original points and archive only incomplete outputs."""
    date.fromisoformat(resume_date)
    root = folder.resolve()
    completed, moved = [], []
    preserved = root / ("interrupted_" + resume_date.replace("-", "_"))
    for source in inputs["results"]:
        for qp in config["qps"]:
            stem = Path(source["raw_path"]).stem
            stream = root / "streams/SirenDevelopment" / f"{Path(source['raw_path']).name}_q{qp}.bin"
            point_log = stream.with_suffix(".json")
            decoded = list(stream.parent.glob(f"{stem}_*kbps.yuv_q{qp}_*kbps.yuv"))
            if point_log.exists():
                recorded = json.loads(point_log.read_text())
                expected_bytes = source["native_width"] * source["native_height"] * 3 // 2 * source["frames"]
                if (not stream.is_file() or recorded["i_frame_num"] + recorded["p_frame_num"] != source["frames"]
                        or len(decoded) != 1 or decoded[0].stat().st_size != expected_bytes):
                    raise ValueError("A completed neural point is inconsistent; inspect it before resuming")
                audit = root / "audit" / Path(source["source"]).stem / f"qp{qp:02d}" / "report.json"
                if audit.exists():
                    evidence = json.loads(audit.read_text())["config"]
                    if file_hash(stream) != evidence["stream_sha256"] or file_hash(decoded[0]) != evidence["decoded_yuv_sha256"]:
                        raise ValueError("A previously audited completed neural point changed")
                completed.append({"point": point_log.name, "stream_sha256": file_hash(stream),
                                  "decoded_yuv_sha256": file_hash(decoded[0]), "point_log_sha256": file_hash(point_log)})
                continue
            for path in [stream, *decoded]:
                if not path.exists():
                    continue
                resolved = path.resolve()
                resolved.relative_to(root)
                target = (preserved / path.name).resolve()
                target.relative_to(root)
                if target.exists():
                    raise ValueError("Preserved interrupted output already exists")
                preserved.mkdir(exist_ok=True)
                information = {"original": str(resolved), "preserved": str(target), "bytes": path.stat().st_size,
                               "sha256": file_hash(path)}
                path.rename(target)
                moved.append(information)
    return {"resume_date": resume_date, "completed_points_verified": completed, "incomplete_outputs_preserved": moved}


def run(args):
    root = Path(__file__).resolve().parent.parent
    vendor = root / "third_party/DCVC/DCVC-family/DCVC-RT"
    python = root / ".runtime/dcvc/Scripts/python.exe"
    revision = subprocess.check_output(["git", "-C", str(root / "third_party/DCVC"), "rev-parse", "HEAD"], text=True).strip()
    if revision != "cbdae87a5445114cdc7f48816da63ea80bdeac40":
        raise ValueError("Neural baseline source revision changed")
    models = [args.models.resolve() / name for name in ("cvpr2025_image.pth.tar", "cvpr2025_video.pth.tar")]
    model_info = [{"name": path.name, "path": str(path), "bytes": path.stat().st_size, "sha256": file_hash(path)} for path in models]
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    for row in inputs["results"]:
        if file_hash(Path(row["raw_path"])) != row["raw_sha256"]:
            raise ValueError("Prepared neural baseline samples changed")
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    command = [str(python), "test_video.py", "--model_path_i", str(models[0]), "--model_path_p", str(models[1]),
               "--rate_num", str(len(args.qps)), "--qp_i", *map(str, args.qps), "--qp_p", *map(str, args.qps),
               "--test_config", str(args.inputs.resolve().with_name("test_config.json")),
               "--cuda", "1", "--cuda_idx", "0", "-w", "1", "--write_stream", "1", "--save_decoded_frame", "1",
               "--force_zero_thres", "0.12", "--force_intra_period", "-1", "--reset_interval", "64",
               "--check_existing", "0", "--verbose", "1", "--verbose_json", "1",
               "--stream_path", str(folder / "streams"), "--output_path", str(folder / "upstream_results.json")]
    config = {"schema": 1, "date": "2026-10-09", "source_revision": revision, "models": model_info,
              "required_checkpoint_bytes": sum(row["bytes"] for row in model_info), "qps": args.qps,
              "input_manifest_sha256": file_hash(args.inputs), "test_config_sha256": file_hash(args.inputs.with_name("test_config.json")),
              "test_script_sha256": file_hash(vendor / "test_video.py"), "command": command,
              "implementation": "original source; locally compiled entropy coder; pure-PyTorch CUDA fallback",
              "runtime_deviations": "Python3.11/PyTorch2.5.1-cu121 versus documented Python3.12/PyTorch2.6-CUDA12.6; not a fused-kernel speed reproduction",
              "storage_accounting": "Bitstream-only and bitstream+copied audio are separate from standalone storage including all model bytes",
              "upstream_metric_definition": "YUV component/weighted mean-frame PSNR; must not compare numerically with pooled native RGB PSNR"}
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Neural baseline configuration changed; use a new directory")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    final = folder / "execution.json"
    if final.exists():
        cached = json.loads(final.read_text())
        if file_hash(folder / "upstream_results.json") != cached["upstream_results_sha256"]:
            raise ValueError("Cached neural baseline log changed")
        for row in cached["artifacts"]:
            if file_hash(Path(row["path"])) != row["sha256"]:
                raise ValueError("Cached neural bitstream/reconstruction changed")
        print("Reusing verified actual-stream neural baseline run")
        return
    if (folder / "streams").exists() and not args.resume:
        raise ValueError("Interrupted neural run has incomplete outputs; use a new output directory")
    actual_command = list(command)
    log_path = folder / "run.log"
    if args.resume:
        receipt = preserve_incomplete_points(folder, inputs, config, args.resume_date)
        actual_command[actual_command.index("--check_existing") + 1] = "1"
        suffix = args.resume_date.replace("-", "_")
        index = 1
        while (folder / f"resume_{suffix}_{index}.json").exists():
            index += 1
        log_path = folder / f"run_resume_{suffix}_{index}.log"
        receipt.update(actual_command=actual_command, original_config_sha256=file_hash(config_path), log=str(log_path))
        (folder / f"resume_{suffix}_{index}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(vendor / "src/cpp")
    environment["OMP_NUM_THREADS"] = "4"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(actual_command, cwd=vendor, env=environment, stdout=log, stderr=log, check=True)
    artifacts = [{"path": str(path), "bytes": path.stat().st_size, "sha256": file_hash(path)}
                 for path in sorted((folder / "streams").rglob("*")) if path.is_file() and path.suffix in (".bin", ".yuv", ".json")]
    result = {"config_sha256": file_hash(config_path), "upstream_results_sha256": file_hash(folder / "upstream_results.json"),
              "artifacts": artifacts, "complete_execution": True, "independent_quality_audit": "pending",
              "models": model_info, "required_checkpoint_bytes": config["required_checkpoint_bytes"]}
    final.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Neural actual-stream execution complete: {len(artifacts)} artifacts; independent quality audit next")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("checkpoints/dcvc_rt_2026_10_09"))
    parser.add_argument("--inputs", type=Path, default=Path("datasets/dcvc_native_2026_10_09/input_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dcvc_native_2026_10_09"))
    parser.add_argument("--qps", type=int, nargs="+", default=[0, 21, 42, 63])
    parser.add_argument("--resume", action="store_true", help="Verify completed points and preserve partial outputs before resuming")
    parser.add_argument("--resume-date", help="ISO date for the interruption/recovery receipt")
    args = parser.parse_args()
    if len(set(args.qps)) != len(args.qps) or any(not 0 <= value <= 63 for value in args.qps):
        raise ValueError("QP values must be unique integers from 0 to 63")
    if args.resume and args.resume_date is None:
        raise ValueError("Provide --resume-date when explicitly resuming")
    run(args)
