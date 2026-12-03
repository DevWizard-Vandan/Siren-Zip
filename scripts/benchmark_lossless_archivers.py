"""Measure ZIP and RAR on existing files and verify exact recovery."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile


def content_sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def sha256(path):
    with path.open("rb") as stream:
        return content_sha256(stream)


def measure(source, rar, scratch):
    original_bytes = source.stat().st_size
    if not original_bytes:
        raise ValueError(f"Expected a nonempty source: {source}")
    original_hash = sha256(source)
    zip_path, rar_path = scratch / "file.zip", scratch / "file.rar"
    with zipfile.ZipFile(zip_path, "x", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.write(source, source.name)
    with zipfile.ZipFile(zip_path) as archive, archive.open(source.name) as member:
        zip_hash = content_sha256(member)

    subprocess.run([str(rar), "a", "-ma5", "-m5", "-ep", "-inul", str(rar_path), str(source)],
                   check=True)
    with subprocess.Popen([str(rar), "p", "-inul", str(rar_path)],
                          stdout=subprocess.PIPE) as process:
        rar_hash = content_sha256(process.stdout)
        if process.wait() != 0:
            raise ValueError(f"RAR extraction failed: {source}")
    if not original_hash == zip_hash == rar_hash == sha256(source):
        raise ValueError(f"Round trip failed or source changed: {source}")

    return {
        "source_name": source.name,
        "original_bytes": original_bytes,
        "original_sha256": original_hash,
        "zip_bytes": zip_path.stat().st_size,
        "zip_extracted_sha256": zip_hash,
        "rar_bytes": rar_path.stat().st_size,
        "rar_extracted_sha256": rar_hash,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rar", required=True, type=Path, help="Path to the RAR command-line encoder")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    rar = args.rar.resolve(strict=True)
    sources = [path.resolve(strict=True) for path in args.files]
    if args.report.exists() or args.report.resolve() in sources:
        parser.error("Choose a new report path")

    banner = subprocess.run([str(rar)], capture_output=True, text=True, check=False).stdout
    rar_version = next(line.strip() for line in banner.splitlines() if line.startswith("RAR "))
    rows = []
    for source in sources:
        with tempfile.TemporaryDirectory(prefix="siren-lossless-") as scratch:
            rows.append(measure(source, rar, Path(scratch)))
        print(f"Verified ZIP and RAR round trips for {source.name}", flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump({"zip": "ZIP DEFLATE level 9", "rar": "RAR5 -m5",
                   "rar_version": rar_version, "sources": rows}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
