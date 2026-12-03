"""Collect non-identifying device/software facts for the team test packet."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess


def collect():
    versions = {}
    for name in ("av", "numpy", "opencv-python", "PySide6", "torch", "zstandard", "psutil"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    ram = None
    try:
        import psutil
        ram = psutil.virtual_memory().total
    except ImportError:
        pass
    ffmpeg = None
    if shutil.which("ffmpeg"):
        ffmpeg = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    return {"os": platform.system(), "os_release": platform.release(), "architecture": platform.machine(),
            "cpu_description": platform.processor(), "ram_bytes": ram, "python": platform.python_version(),
            "packages": versions, "ffmpeg": ffmpeg,
            "scope": "No hostname, account name, serial number, network address or credentials collected"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(collect(), output, indent=2)
        output.write("\n")
    print(f"Device facts saved to {args.output}")
