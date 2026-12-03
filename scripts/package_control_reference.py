"""Make an audited conventional control playable in the experimental .neura viewer.

The result has zero correction records and is explicitly a codec reference.
It does not demonstrate neural compression or a new coding algorithm.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.verify_hybrid_mvp import file_hash
from src.hybrid.sparse_residual import RECORD, encode_records, pack_sparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("runs/matched_size_1080_2026_10_02/report.json"))
    parser.add_argument("--codec", choices=["h264", "hevc", "av1"], default="av1")
    parser.add_argument("--output", type=Path, default=Path("shangchi_13s_av1_1080_reference.neura"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    control = next(row for row in report["controls"] if row["codec"] == args.codec)
    video, archive = Path(control["video_path"]), Path(control["archive_path"])
    if file_hash(video) != control["video_sha256"] or file_hash(archive) != control["archive_sha256"]:
        raise ValueError("Control payload differs from the audited experiment")
    with zipfile.ZipFile(archive) as packaged:
        audio = packaged.read("audio.opus")
    size = pack_sparse(args.output, video.read_bytes(), audio, encode_records(np.empty(0, dtype=RECORD)),
                       control.get("geometry", report["geometry"]), report["config"]["source_sha256"], args.codec)
    if size > report["hybrid_bytes"]:
        args.output.unlink()
        raise ValueError("Playable wrapper exceeds the experiment's whole-file ceiling")
    print(f"Conventional {args.codec.upper()} reference, zero corrections: {size:,} bytes")
    print(f"SHA-256: {file_hash(args.output)}")


if __name__ == "__main__":
    main()
