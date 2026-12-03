"""Independently audit actual decoded neural YUV and charged model dependencies."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import av
import cv2
import numpy as np
from scripts.benchmark_matched_size import save_json
from scripts.verify_hybrid_mvp import audio_hash, file_hash, psnr
from src.hybrid.media_capture import BT709_RGB, PyAVCapture, frame_to_bgr


def audit_point(source_info, stream, decoded, folder, config):
    source = Path(source_info["source"])
    frames, width, height = source_info["frames"], source_info["native_width"], source_info["native_height"]
    frame_bytes = width * height * 3 // 2
    if decoded.stat().st_size != frame_bytes * frames:
        raise ValueError("Actual decoded neural YUV has missing/extra frame bytes")
    folder.mkdir(parents=True, exist_ok=True)
    audit_config = {"schema": 1, "source_sha256": file_hash(source), "stream_sha256": file_hash(stream),
                    "decoded_yuv_sha256": file_hash(decoded), "frames": frames, "native_width": width, "native_height": height,
                    "rgb_contract": BT709_RGB, "source_revision": config["source_revision"], "qps": config["qps"],
                    "models": config["models"], "metric": "pooled native RGB; RGB inverse BT.709 VMAF v0.6.1 and float SSIM"}
    if audit_config["source_sha256"] != source_info["source_sha256"]:
        raise ValueError("Neural audit source differs from frozen input")
    report_path = folder / "report.json"
    if report_path.exists():
        cached = json.loads(report_path.read_text())
        if (cached["config"] != audit_config or file_hash(folder / "per_frame.csv") != cached["per_frame_csv_sha256"]
                or file_hash(folder / "vmaf_frames.json") != cached["vmaf_frame_log_sha256"]
                or (cached.get("payload_bundle") and file_hash(Path(cached["payload_bundle"])) != cached["payload_bundle_sha256"])):
            raise ValueError("Cached neural audit changed")
        return cached
    fps = Fraction(source_info["fps_num"], source_info["fps_den"])
    time_filter = f"settb=expr={fps.denominator}/{fps.numerator},setpts=N"
    graph = (f"[0:v]{time_filter},format=yuv420p[reference];"
             f"[1:v]scale={width}:{height}:flags=bilinear:in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,"
             f"setparams=colorspace=bt709:color_trc=bt709:color_primaries=bt709,{time_filter}[distorted];"
             "[distorted][reference]libvmaf=log_fmt=json:log_path=vmaf_frames.json:model=version=vmaf_v0.6.1:"
             "feature=name=float_ssim:n_threads=4:n_subsample=1:shortest=1:repeatlast=0")
    command = ["ffmpeg", "-hide_banner", "-nostats", "-threads", "4", "-i", str(source),
               "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
               "-framerate", str(fps), "-i", "pipe:0", "-filter_complex_threads", "1", "-filter_complex", graph,
               "-an", "-fps_mode", "passthrough", "-f", "null", "-"]
    capture = PyAVCapture(source, frames, fps, rgb_contract=BT709_RGB)
    errors, frame_scores, total = [], [], 0.0
    rgb_digest = hashlib.sha256()
    try:
        with (folder / "metric.log").open("w", encoding="utf-8") as log, decoded.open("rb") as raw:
            process = subprocess.Popen(command, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            try:
                for index in range(frames):
                    payload = raw.read(frame_bytes)
                    ok, reference = capture.read()
                    if len(payload) != frame_bytes or not ok:
                        raise ValueError(f"Neural reconstruction/reference ended at frame {index}")
                    array = np.frombuffer(payload, np.uint8).reshape(height * 3 // 2, width)
                    frame = av.VideoFrame.from_ndarray(array, format="yuv420p")
                    # Raw YUV has no in-band tags; this interpretation is declared
                    # by the frozen supported-source protocol and audit metadata.
                    frame.colorspace = frame.color_range = frame.color_primaries = frame.color_trc = 1
                    reconstructed = frame_to_bgr(frame, BT709_RGB)
                    error = cv2.norm(reference, reconstructed, cv2.NORM_L2SQR)
                    score = psnr(error, reference.size)
                    errors.append({"frame": index, "native_rgb_sse": error, "native_rgb_psnr_db": score})
                    frame_scores.append(score)
                    total += error
                    rgb = cv2.cvtColor(reconstructed, cv2.COLOR_BGR2RGB).tobytes()
                    rgb_digest.update(rgb)
                    process.stdin.write(rgb)
                if raw.read(1):
                    raise ValueError("Extra neural reconstruction samples")
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError("Neural VMAF process failed; inspect saved metric log")
            except BaseException:
                process.kill()
                process.wait()
                raise
            finally:
                if not process.stdin.closed:
                    process.stdin.close()
    finally:
        capture.release()
    metrics = json.loads((folder / "vmaf_frames.json").read_text())
    if [row["frameNum"] for row in metrics["frames"]] != list(range(frames)):
        raise ValueError("Neural perceptual audit did not measure every aligned frame")
    with (folder / "per_frame.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(errors[0]))
        writer.writeheader()
        writer.writerows(errors)
    complete_clip = frames == source_info["source_frames"]
    audio_bytes = None
    pcm = None
    bundle = None
    if complete_clip:
        audio_path = folder.parent / "source_audio.m4a"
        if not audio_path.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(source), "-map", "0:a:0", "-vn", "-c:a", "copy", str(audio_path)], check=True)
        pcm = audio_hash(audio_path)
        if pcm != audio_hash(source):
            raise ValueError("Neural reference copied AAC differs from source samples")
        audio_bytes = audio_path.stat().st_size
        manifest = {"profile": "siren-dcvc-rt-reference-v1", "standalone": False,
                    "source_sha256": source_info["source_sha256"], "width": width, "height": height, "frames": frames,
                    "fps_num": fps.numerator, "fps_den": fps.denominator, "color": "limited-range BT.709 YUV420",
                    "codec_revision": config["source_revision"], "external_models": config["models"],
                    "members": {"video.bin": {"bytes": stream.stat().st_size, "sha256": audit_config["stream_sha256"]},
                                "audio.m4a": {"bytes": audio_bytes, "sha256": file_hash(audio_path)}}}
        bundle = folder / "payload_bundle.zip"
        if bundle.exists():
            raise ValueError("Incomplete neural payload bundle exists without an audit; use a new audit directory")
        with zipfile.ZipFile(bundle, "x") as archive:
            archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True, separators=(",", ":")), compress_type=zipfile.ZIP_DEFLATED)
            archive.write(stream, "video.bin", compress_type=zipfile.ZIP_STORED)
            archive.write(audio_path, "audio.m4a", compress_type=zipfile.ZIP_STORED)
    size = None if bundle is None else bundle.stat().st_size
    model_bytes = config["required_checkpoint_bytes"]
    result = {"config": audit_config, "stream": str(stream), "decoded_yuv": str(decoded), "frames": frames,
              "full_source_clip": complete_clip, "stream_bytes": stream.stat().st_size,
              "payload_bundle": None if bundle is None else str(bundle), "payload_bundle_bytes": size,
              "payload_bundle_sha256": None if bundle is None else file_hash(bundle),
              "payload_source_ratio_excluding_models": None if size is None else size / source_info["source_bytes"],
              "required_checkpoint_bytes": model_bytes,
              "standalone_lower_bound_bytes": None if size is None else size + model_bytes,
              "standalone_lower_bound_source_ratio": None if size is None else (size + model_bytes) / source_info["source_bytes"],
              "standalone_lower_bound_exceeds_30_percent": None if size is None else size + model_bytes > source_info["source_bytes"] * .30,
              "audio_identical": None if pcm is None else True, "audio_float32_sha256": None if pcm is None else pcm[0],
              "audio_pcm_bytes": None if pcm is None else pcm[1], "copied_audio_bytes": audio_bytes,
              "global_native_rgb_psnr_db": psnr(total, frames * width * height * 3),
              "worst_native_frame_rgb_psnr_db": min(frame_scores),
              "vmaf_mean": float(np.mean([row["metrics"]["vmaf"] for row in metrics["frames"]])),
              "float_ssim_mean": float(np.mean([row["metrics"]["float_ssim"] for row in metrics["frames"]])),
              "actual_reconstructed_rgb_sha256": rgb_digest.hexdigest(), "per_frame_csv_sha256": file_hash(folder / "per_frame.csv"),
              "vmaf_frame_log_sha256": file_hash(folder / "vmaf_frames.json"), "command": command,
              "limitations": ["Adapted pure-PyTorch fallback, not published fused-kernel performance",
                              "Payload bundle requires external models; not a standalone player archive",
                              "Standalone bytes are a conservative lower bound in the provided checkpoint representation, not optimal model packing",
                              "Independent metrics use actual written uint8 reconstruction, unlike upstream float/weighted-YUV metrics",
                              "Development inputs; no subjective equivalence or Siren-Zip novelty claim"]}
    save_json(report_path, result)
    return result


def run(args):
    config = json.loads(args.execution.with_name("config.json").read_text())
    for model in config["models"]:
        if file_hash(Path(model["path"])) != model["sha256"]:
            raise ValueError("Required neural model dependency changed")
    execution = json.loads(args.execution.read_text()) if args.execution.exists() else None
    if execution is None and not args.allow_incomplete:
        raise ValueError("Finish neural execution or explicitly audit completed points in an active run")
    if execution is not None:
        if not execution["complete_execution"] or file_hash(args.execution.with_name("config.json")) != execution["config_sha256"]:
            raise ValueError("Neural execution configuration changed/incomplete")
        for artifact in execution["artifacts"]:
            if file_hash(Path(artifact["path"])) != artifact["sha256"]:
                raise ValueError("Actual neural bitstream/reconstruction changed")
    inputs = json.loads(args.inputs.read_text())
    if file_hash(args.inputs) != config["input_manifest_sha256"]:
        raise ValueError("Neural source input manifest changed")
    folder = args.execution.parent / "audit"
    results = []
    for source in inputs["results"]:
        if file_hash(Path(source["raw_path"])) != source["raw_sha256"]:
            raise ValueError("Prepared neural input samples changed")
        for qp in config["qps"]:
            stream = args.execution.parent / "streams/SirenDevelopment" / f"{Path(source['raw_path']).name}_q{qp}.bin"
            point_log = stream.with_suffix(".json")
            if execution is None and not point_log.exists():
                continue
            log = json.loads(point_log.read_text())
            if log["i_frame_num"] + log["p_frame_num"] != source["frames"]:
                raise ValueError("Upstream point frame count differs from the requested input")
            # Reproduce only the upstream filename rule; this 30fps kbps suffix
            # is never used as a source-relative rate measurement.
            suffix_kbps = int(stream.stat().st_size * 8 / (source["frames"] / 30) / 1000)
            decoded = Path(str(stream.with_suffix(".yuv")).replace(".yuv", f"_{suffix_kbps}kbps.yuv"))
            if not decoded.is_file():
                raise ValueError("Actual upstream neural reconstruction is missing")
            print(f"NEURAL AUDIT {Path(source['source']).stem} QP{qp}: every actual decoded frame", flush=True)
            result = audit_point(source, stream, decoded, folder / Path(source["source"]).stem / f"qp{qp:02d}", config)
            results.append({"source": source["source"], "source_bytes": source["source_bytes"], "qp": qp, **result})
            print(f"NEURAL RESULT PSNR={result['global_native_rgb_psnr_db']:.3f}, VMAF={result['vmaf_mean']:.3f}", flush=True)
            save_json(args.execution.with_name("audit_summary.json"), {"results": results, "complete": False})
    save_json(args.execution.with_name("audit_summary.json"), {"results": results, "complete": execution is not None,
              "execution_sha256": None if execution is None else file_hash(args.execution), "models": config["models"],
              "required_checkpoint_bytes": config["required_checkpoint_bytes"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution", type=Path, default=Path("runs/dcvc_native_2026_10_09/execution.json"))
    parser.add_argument("--inputs", type=Path, default=Path("datasets/dcvc_native_2026_10_09/input_manifest.json"))
    parser.add_argument("--allow-incomplete", action="store_true", help="Audit only already completed points while the original run continues")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    run(args)
