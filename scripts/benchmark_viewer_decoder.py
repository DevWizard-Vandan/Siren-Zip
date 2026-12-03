"""Compare software viewer decoders, verifying identical reconstructed RGB.

Run after encoders finish. Timings omit GUI/audio, loading and display. PyAV
requests four codec threads; OpenCV decoder threading remains automatic.
"""
import argparse
from fractions import Fraction
import hashlib
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import av
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.benchmark_matched_size import save_json
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.media_capture import PyAVCapture
from src.hybrid.sparse_residual import SparseReader


def benchmark(path):
    results = []
    with SparseReader(path) as reader:
        video = reader.manifest["video"]
        for backend in ("opencv", "pyav"):
            capture = reader.open_capture() if backend == "opencv" else PyAVCapture(reader.base_path, video["frames"], Fraction(video["fps_num"], video["fps_den"]))
            times, digest = [], hashlib.sha256()
            first_frame_ms = None
            try:
                for index in range(video["frames"]):
                    started = time.perf_counter()
                    ok, bgr = capture.read()
                    if not ok:
                        raise ValueError("Decoder ended early")
                    rgb = reader.reconstruct(index, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    elapsed = (time.perf_counter() - started) * 1000
                    if index == 0:
                        first_frame_ms = elapsed
                    if index >= 5:
                        times.append(elapsed)
                    digest.update(rgb.tobytes())  # explicitly outside timed region
                if capture.read()[0]:
                    raise ValueError("Decoder returned extra frames")
                results.append({"backend": backend, "codec": getattr(capture, "codec", "OpenCV default"),
                                "codec_thread_setting": 4 if backend == "pyav" else "automatic",
                                "frames": video["frames"], "timed_frames": len(times), "first_frame_ms": first_frame_ms,
                                "mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95)),
                                "p99_ms": float(np.percentile(times, 99)), "throughput_fps": 1000 / float(np.mean(times)),
                                "fraction_above_16_67ms": float(np.mean(np.asarray(times) > 1000 / 60)),
                                "reconstructed_rgb_sha256": digest.hexdigest()})
            finally:
                capture.release()
    if results[0]["reconstructed_rgb_sha256"] != results[1]["reconstructed_rgb_sha256"]:
        raise ValueError("Viewer decoder changed reconstructed RGB pixels")
    return {"archive": str(path), "archive_sha256": file_hash(path), "geometry": video, "results": results,
            "identical_reconstructed_rgb": True, "scope": "Sequential software decode + RGB + actual sparse corrections; excludes startup warmup, hashing, GUI, audio and display",
            "environment": {"python": platform.python_version(), "platform": platform.platform(), "pyav": av.__version__,
                            "pyav_libraries": av.library_versions, "opencv": cv2.__version__, "opencv_operation_threads": cv2.getNumThreads()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path("runs/native_corrections_2026_10_02/01_faces_speech/sparse_native/01_faces_speech_sparse_native.neura"))
    parser.add_argument("--output", type=Path, default=Path("runs/native_corrections_2026_10_02/viewer_decoder_benchmark.json"))
    args = parser.parse_args()
    cv2.setNumThreads(4)
    thread_limit = threadpool_limits(limits=4)
    result = benchmark(args.file.resolve())
    save_json(args.output, result)
    print(result)
