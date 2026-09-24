"""Entrypoint to launch the complete Siren-VLC Universal Media Player.

This script detects whether it is running inside a console (python.exe) and, if so,
re-launches itself via pythonw.exe so that:
  1. The GUI window is fully detached from PowerShell / cmd.
  2. Ctrl+C in the terminal does NOT kill the player.
  3. The window appears in the foreground and stays there.
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys


def _find_pythonw() -> str:
    """Return path to pythonw.exe adjacent to the current python.exe, or 'pythonw'."""
    python_exe = sys.executable
    base_dir = os.path.dirname(python_exe)
    candidate = os.path.join(base_dir, "pythonw.exe")
    if os.path.isfile(candidate):
        return candidate
    import shutil
    found = shutil.which("pythonw")
    return found or python_exe


def _is_console_python() -> bool:
    """Return True when running as python.exe (has a console window)."""
    exe = os.path.basename(sys.executable).lower()
    return exe == "python.exe"


def _silence_streams() -> None:
    """Redirect stdout/stderr to devnull so emoji print() calls never crash pythonw."""
    devnull = open(os.devnull, "w", encoding="utf-8")
    sys.stdout = devnull
    sys.stderr = devnull


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Siren-VLC Media Player.")
    parser.add_argument(
        "--file", type=str, default=None,
        help="Path to .neura container or standard video (.mp4, .mkv)",
    )
    parser.add_argument(
        "--baseline", type=str, default=None,
        help="Optional path to baseline video for split-screen comparison",
    )
    parser.add_argument(
        "--_relaunched", action="store_true",
        help=argparse.SUPPRESS,  # internal flag to prevent re-spawn loop
    )
    args = parser.parse_args()

    # ── Re-launch via pythonw.exe if we're in a console and not already relaunched ──
    if _is_console_python() and not args._relaunched:
        pythonw = _find_pythonw()
        script = os.path.abspath(__file__)
        cmd = [pythonw, script, "--_relaunched"]
        if args.file:
            cmd += ["--file", args.file]
        if args.baseline:
            cmd += ["--baseline", args.baseline]

        print("[Siren-VLC] Launching in detached window mode ...", flush=True)
        print(f"   (pythonw: {pythonw})", flush=True)

        # DETACHED_PROCESS + CREATE_NEW_PROCESS_GROUP keeps the player alive
        # even after the terminal closes or Ctrl+C is pressed.
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        subprocess.Popen(
            cmd,
            creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
            close_fds=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("[Siren-VLC] Launched! Check your taskbar or press Alt+Tab.", flush=True)
        return  # exit the console process immediately

    # ── We are already running as pythonw (no console) — launch the GUI directly ──
    # pythonw has no real stdout/stderr; any print() with non-cp1252 chars will crash.
    # Silence all output so emoji in main_window.py never cause a UnicodeEncodeError.
    _silence_streams()

    # Ensure root workspace is in sys.path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

    from src.ui.main_window import launch_player_app  # noqa: PLC0415

    file_to_load = args.file if args.file and os.path.exists(args.file) else None
    baseline_file = args.baseline if args.baseline and os.path.exists(args.baseline) else None

    launch_player_app(neura_path=file_to_load, baseline_path=baseline_file)


if __name__ == "__main__":
    main()
