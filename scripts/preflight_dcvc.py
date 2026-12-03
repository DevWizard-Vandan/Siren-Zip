"""Verify the pinned DCVC-RT entropy coder and runtime without claiming quality."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

root = Path(__file__).resolve().parent.parent
vendor = root / "third_party/DCVC/DCVC-family/DCVC-RT"
sys.path.insert(0, str(vendor))
sys.path.insert(0, str(vendor / "src/cpp"))
import MLCodec_extensions_cpp as coder
from src.layers.cuda_inference import CUSTOMIZED_CUDA_INFERENCE
from src.models.image_model import DMCI
from src.models.video_model import DMC


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def run():
    results = []
    expected = np.random.default_rng(20261009).integers(-7, 8, 400, dtype=np.int16).astype(np.int8)
    cdf = np.array([coder.pmf_to_quantized_cdf([.25, .5, .25], 16)], dtype=np.int32)
    lengths, offsets = np.array([4], np.int32), np.array([-1], np.int32)
    packed = expected.astype(np.int16) << 8
    for two in (False, True):
        encoder, decoder = coder.RansEncoder(), coder.RansDecoder()
        encoder.set_use_two_encoders(two)
        decoder.set_use_two_decoders(two)
        group = encoder.add_cdf(cdf, lengths, offsets)
        assert decoder.add_cdf(cdf, lengths, offsets) == group
        encoder.encode_y(packed, group)
        encoder.flush()
        stream = encoder.get_encoded_stream()
        decoder.set_stream(stream)
        actual = decoder.decode_and_get_y(np.zeros(len(expected), np.uint8), group)
        if not np.array_equal(expected, actual):
            raise ValueError("Built entropy coder changed symbols")
        results.append({"two_coders": two, "symbols": len(expected), "stream_bytes": len(stream),
                        "stream_sha256": hashlib.sha256(stream.tobytes()).hexdigest(), "decoded_symbols_identical": True})
    revision = subprocess.check_output(["git", "-C", str(root / "third_party/DCVC"), "rev-parse", "HEAD"], text=True).strip()
    if revision != "cbdae87a5445114cdc7f48816da63ea80bdeac40":
        raise ValueError("Pinned baseline source revision changed")
    result = {"schema": 1, "date": "2026-10-09", "source_revision": revision,
              "upstream": "https://github.com/microsoft/DCVC/tree/" + revision + "/DCVC-family/DCVC-RT",
              "python": sys.version, "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "entropy_module_sha256": digest(Path(coder.__file__)), "roundtrips": results,
              "model_classes_imported": [DMCI.__name__, DMC.__name__], "custom_cuda_inference": CUSTOMIZED_CUDA_INFERENCE,
              "runtime_deviations": ["Direct in-place build under Python 3.11; upstream packaging requires Python >=3.12",
                                     "Local PyTorch 2.5.1/cu121; upstream documents PyTorch 2.6/CUDA12.6",
                                     "Pure PyTorch fallback, not the fused CUDA implementation"],
              "model_checkpoint_status": "user-provided local copies available" if all((root / "checkpoints/dcvc_rt_2026_10_09" / name).is_file() for name in ("cvpr2025_image.pth.tar", "cvpr2025_video.pth.tar")) else "not present; published endpoints returned HTTP403",
              "preflight_measures_neural_quality": False}
    folder = root / "runs/neural_baseline_2026_10_09"
    folder.mkdir(exist_ok=True)
    (folder / "preflight.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
