"""Decode a frozen neural payload without opening its original source video.

Requires the separately charged models and pinned reference implementation.
Hashes actual YUV output in memory; this is not a player-speed benchmark.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def run(args):
    root = Path(__file__).resolve().parent.parent
    vendor = root / "third_party/DCVC/DCVC-family/DCVC-RT"
    sys.path.insert(0, str(vendor))
    sys.path.insert(0, str(vendor / "src/cpp"))
    import torch
    from src.models.image_model import DMCI
    from src.models.video_model import DMC
    from src.utils.common import get_state_dict, set_torch_env
    from src.utils.stream_helper import SPSHelper, NalType, read_header, read_sps_remaining, read_ip_remaining
    from src.utils.transforms import yuv_444_to_420
    revision = subprocess.check_output(["git", "-C", str(root / "third_party/DCVC"), "rev-parse", "HEAD"], text=True).strip()
    if revision != "cbdae87a5445114cdc7f48816da63ea80bdeac40":
        raise ValueError("Offline reference decoder revision changed")
    audit = json.loads(args.audit.read_text())
    bundle = Path(audit["payload_bundle"])
    if file_hash(bundle) != audit["payload_bundle_sha256"]:
        raise ValueError("Frozen neural payload bundle changed")
    with zipfile.ZipFile(bundle) as archive:
        if sorted(archive.namelist()) != ["audio.m4a", "manifest.json", "video.bin"]:
            raise ValueError("Unexpected offline reference members")
        manifest = json.loads(archive.read("manifest.json"))
        stream = archive.read("video.bin")
        if hashlib.sha256(stream).hexdigest() != manifest["members"]["video.bin"]["sha256"]:
            raise ValueError("Neural stream integrity failure")
        audio = archive.read("audio.m4a")
        if hashlib.sha256(audio).hexdigest() != manifest["members"]["audio.m4a"]["sha256"]:
            raise ValueError("Audio payload integrity failure")
    if manifest["codec_revision"] != revision or manifest["frames"] != audit["frames"]:
        raise ValueError("Offline payload contract differs from audited execution")
    for model in manifest["external_models"]:
        if file_hash(Path(model["path"])) != model["sha256"]:
            raise ValueError("Required model dependency changed")
    models = {row["name"]: Path(row["path"]) for row in manifest["external_models"]}
    set_torch_env()
    device = torch.device("cuda:0")
    intra, video = DMCI(), DMC()
    intra.load_state_dict(get_state_dict(models["cvpr2025_image.pth.tar"]))
    video.load_state_dict(get_state_dict(models["cvpr2025_video.pth.tar"]))
    for model in (intra, video):
        model.to(device).eval()
        model.update(.12)
        model.half()
        model.set_use_two_entropy_coders(manifest["width"] * manifest["height"] > 1280 * 720)
    video.set_curr_poc(0)
    data = io.BytesIO(stream)
    helper = SPSHelper()
    digest = hashlib.sha256()
    with torch.no_grad():
        for index in range(manifest["frames"]):
            header = read_header(data)
            while header["nal_type"] == NalType.NAL_SPS:
                helper.add_sps_by_id(read_sps_remaining(data, header["sps_id"]))
                header = read_header(data)
            sps = helper.get_sps_by_id(header["sps_id"])
            if sps is None or (sps["width"], sps["height"]) != (manifest["width"], manifest["height"]):
                raise ValueError("Neural SPS differs from the recorded native geometry")
            qp, payload = read_ip_remaining(data)
            if header["nal_type"] == NalType.NAL_I:
                decoded = intra.decompress(payload, sps, qp)
                video.clear_dpb()
                video.add_ref_frame(None, decoded["x_hat"])
            elif header["nal_type"] == NalType.NAL_P:
                if sps["use_ada_i"]:
                    video.reset_ref_feature()
                decoded = video.decompress(payload, sps, qp)
            else:
                raise ValueError("Unsupported neural unit type")
            frame = decoded["x_hat"][:, :, :manifest["height"], :manifest["width"]]
            y, uv = yuv_444_to_420(frame)
            # Match the original actual-output writer exactly: Y rounded, UV cast.
            y = torch.clamp(y * 255, 0, 255).round().to(torch.uint8).squeeze(0).cpu().numpy()
            uv = torch.clamp(uv * 255, 0, 255).to(torch.uint8).squeeze(0).cpu().numpy()
            digest.update(y.tobytes())
            digest.update(uv.tobytes())
            if index % 100 == 0:
                print(f"Source-free neural decode: {index + 1}/{manifest['frames']}", flush=True)
    if data.read(1):
        raise ValueError("Neural stream has extra unconsumed units")
    if digest.hexdigest() != audit["config"]["decoded_yuv_sha256"]:
        raise ValueError("Source-free decode differs from independently audited reconstruction")
    result = {"frames": manifest["frames"], "payload_sha256": file_hash(bundle),
              "decoded_yuv_sha256": digest.hexdigest(), "identical_to_audited_output": True,
              "original_source_opened": False, "required_models": manifest["external_models"],
              "scope": "Reference payload plus charged external models; no original source video; not GUI or playback timing"}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Source-free decode hash matches every audited native frame")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=Path("runs/dcvc_native_2026_10_09/audit/01_faces_speech/qp42/report.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/dcvc_native_2026_10_09/offline_decode_check.json"))
    run(parser.parse_args())
