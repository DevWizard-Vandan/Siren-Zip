"""Entrypoint to launch the complete Siren-VLC Universal Media Player.

Strategy: spawn pythonw.exe as a normal GUI process (no DETACHED_PROCESS flag).
The parent console exits immediately, so Ctrl+C in the terminal does NOT kill
the player. The player window is shown in the foreground via Win32 calls.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


def _find_pythonw() -> str:
    """Return path to pythonw.exe adjacent to the current python.exe."""
    base_dir = os.path.dirname(sys.executable)
    candidate = os.path.join(base_dir, "pythonw.exe")
    if os.path.isfile(candidate):
        return candidate
    import shutil
    found = shutil.which("pythonw")
    return found or sys.executable


def _is_console_python() -> bool:
    """Return True when running as python.exe (has a console window)."""
    return os.path.basename(sys.executable).lower() == "python.exe"


def _redirect_streams_to_log() -> None:
    """Redirect stdout/stderr to a log file (pythonw has no console)."""
    log_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "vlc_crash.log")
    )
    try:
        log_file = open(log_path, "w", encoding="utf-8")
        sys.stdout = log_file
        sys.stderr = log_file
        print(f"[Siren-VLC] pythonw started, logging to: {log_path}", flush=True)
    except Exception:
        pass  # Can't even open log — silently ignore


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Siren-VLC Media Player.")
    parser.add_argument("--file", type=str, default=None)
    parser.add_argument("--baseline", type=str, default=None)
    parser.add_argument("--_relaunched", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    # ── Step 1: If running as python.exe, re-spawn as pythonw.exe ──
    # pythonw.exe is the Windows GUI host — no console, completely immune to
    # Ctrl+C from the parent terminal. We do NOT use DETACHED_PROCESS because
    # that breaks the desktop window station and prevents Qt windows from showing.
    if _is_console_python() and not args._relaunched:
        pythonw = _find_pythonw()
        script = os.path.abspath(__file__)
        cmd = [pythonw, script, "--_relaunched"]
        if args.file:
            cmd += ["--file", args.file]
        if args.baseline:
            cmd += ["--baseline", args.baseline]

        print("[Siren-VLC] Launching GUI player window ...", flush=True)
        print(f"   Using: {pythonw}", flush=True)

        # Use STARTUPINFO to hide any incidental console the child might inherit,
        # but do NOT use DETACHED_PROCESS (breaks Qt window visibility).
        # CREATE_NEW_PROCESS_GROUP prevents Ctrl+C propagation from parent.
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0  # SW_HIDE — hide any console window, not the Qt GUI

        subprocess.Popen(
            cmd,
            creationflags=CREATE_NEW_PROCESS_GROUP,
            startupinfo=si,
            close_fds=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("[Siren-VLC] Player window is opening. Check your taskbar or Alt+Tab.", flush=True)
        return

    # ── Step 2: We ARE pythonw.exe — redirect streams then run the GUI ──
    _redirect_streams_to_log()

    # Add project root to path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

    from src.ui.main_window import launch_player_app  # noqa: PLC0415

    file_to_load = args.file if args.file and os.path.exists(args.file) else None
    baseline_file = args.baseline if args.baseline and os.path.exists(args.baseline) else None

    launch_player_app(neura_path=file_to_load, baseline_path=baseline_file)


if __name__ == "__main__":
    main()
