"""Unified command-line dispatcher for Siren-Zip workflows."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_script(script_name: str, extra_args: Sequence[str]) -> int:
    script_path = PROJECT_ROOT / "scripts" / script_name
    if not script_path.is_file():
        raise FileNotFoundError(f"Script not found: {script_path}")
    completed = subprocess.run([sys.executable, str(script_path), *extra_args], cwd=PROJECT_ROOT)
    return int(completed.returncode)


def _cmd_inspect(path: str, *, as_json: bool) -> int:
    from src.player.neura_probe import inspect_neura

    desc = inspect_neura(path)
    payload = {
        "path": str(desc.path),
        "kind": desc.kind.value,
        "profile": desc.profile,
        "version": desc.version,
        "is_zip_archive": desc.is_zip_archive,
        "file_size": desc.file_size,
        "manifest": desc.manifest,
    }
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(f"Path    : {payload['path']}")
        print(f"Profile : {payload['profile']} (v{payload['version']}, {payload['kind']})")
        print(f"Format  : {'ZIP archive' if desc.is_zip_archive else 'Binary INR container'}")
        print(f"Size    : {desc.file_size:,} bytes")
        if isinstance(desc.manifest, dict):
            video = desc.manifest.get("video")
            if isinstance(video, dict):
                print(
                    f"Video   : {video.get('width')}x{video.get('height')} | "
                    f"{video.get('frames')} frames | {video.get('fps_num')}/{video.get('fps_den')} fps"
                )
            elif "width" in desc.manifest and "height" in desc.manifest:
                print(
                    f"Video   : {desc.manifest.get('width')}x{desc.manifest.get('height')} | "
                    f"{desc.manifest.get('fps')} fps | {desc.manifest.get('total_chunks', 1)} chunk(s)"
                )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="siren-zip",
        description="Unified CLI for SIREN-VLC playback, .neura inspection, auditing, and web serving.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_p = sub.add_parser("inspect", help="Inspect a .neura file header or manifest")
    inspect_p.add_argument("path", help="Path to a .neura archive or binary container")
    inspect_p.add_argument("--json", action="store_true", help="Emit JSON output")

    sub.add_parser("play", help="Launch the SIREN-VLC desktop player (forwards extra flags)")
    sub.add_parser("web", help="Start the WebGPU browser player HTTP server (forwards extra flags)")
    sub.add_parser("audit", help="Run the independent native archive auditor (forwards extra flags)")
    sub.add_parser("export", help="Run the neural container exporter (forwards extra flags)")
    sub.add_parser("build", help="Build the standalone SIREN-VLC executable (forwards extra flags)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, remainder = parser.parse_known_args(list(argv) if argv is not None else None)

    if args.command == "inspect":
        return _cmd_inspect(args.path, as_json=args.json)

    script_map = {
        "play": "launch_vlc.py",
        "web": "serve_web_player.py",
        "audit": "audit_archive.py",
        "export": "export_neura.py",
        "build": "build_exe.py",
    }
    return _run_script(script_map[args.command], remainder)


if __name__ == "__main__":
    raise SystemExit(main())
