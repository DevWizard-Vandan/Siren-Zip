"""Launch Siren-VLC on the invoking process's Windows desktop.

Keeping the GUI in this process makes startup errors visible in the terminal.
Windowed builds without a console write errors to vlc_crash.log.
"""

from __future__ import annotations

import argparse
import os
import sys


def _report_windows_desktop() -> None:
    if os.name != "nt":
        return

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.GetThreadDesktop.argtypes = [wintypes.DWORD]
    user32.GetThreadDesktop.restype = wintypes.HANDLE
    user32.OpenInputDesktop.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    user32.OpenInputDesktop.restype = wintypes.HANDLE
    user32.CloseDesktop.argtypes = [wintypes.HANDLE]
    user32.CloseDesktop.restype = wintypes.BOOL
    user32.GetUserObjectInformationW.argtypes = [
        wintypes.HANDLE, wintypes.INT, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetUserObjectInformationW.restype = wintypes.BOOL

    def desktop_name(handle: int) -> str:
        if not handle:
            return f"unavailable (Windows error {ctypes.get_last_error()})"
        name = ctypes.create_unicode_buffer(256)
        needed = wintypes.DWORD()
        if not user32.GetUserObjectInformationW(
            handle, 2, name, ctypes.sizeof(name), ctypes.byref(needed)
        ):
            return f"unavailable (Windows error {ctypes.get_last_error()})"
        return name.value

    current = desktop_name(user32.GetThreadDesktop(kernel32.GetCurrentThreadId()))
    input_handle = user32.OpenInputDesktop(0, False, 1)
    active = desktop_name(input_handle)
    if input_handle:
        user32.CloseDesktop(input_handle)
    print(f"[Siren-VLC] Process desktop: {current}; active desktop: {active}", flush=True)


def _schedule_window_report() -> None:
    import ctypes
    from ctypes import wintypes

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])

    def report() -> None:
        found = False
        for window in app.topLevelWidgets():
            if window.windowTitle() != "Siren-VLC Media Player" and not window.windowTitle().startswith("Siren-Zip hybrid MVP"):
                continue
            found = True
            hwnd = int(window.winId())
            rect = wintypes.RECT()
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
            user32.GetWindow.argtypes = [wintypes.HWND, ctypes.c_uint]
            user32.GetWindow.restype = wintypes.HWND
            exstyle = user32.GetWindowLongPtrW(hwnd, -20)
            owner = user32.GetWindow(hwnd, 4)
            cloaked = wintypes.DWORD()
            dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
            dwm_status = dwmapi.DwmGetWindowAttribute(
                hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
            )
            print(
                f"[Siren-VLC] Window: Qt visible={window.isVisible()}, "
                f"Windows visible={bool(user32.IsWindowVisible(hwnd))}, "
                f"rect=({rect.left}, {rect.top}, {rect.right}, {rect.bottom}), "
                f"cloaked={cloaked.value if dwm_status == 0 else 'unknown'}, "
                f"minimized={bool(user32.IsIconic(hwnd))}, "
                f"exstyle=0x{exstyle:x}, owner={owner or 0}, handle={hwnd}",
                flush=True,
            )
        if not found:
            print("[Siren-VLC] No player window exists in Qt.", flush=True)

    QTimer.singleShot(3000, report)


def _configure_output() -> None:
    """Keep diagnostics readable with or without an attached console."""
    if sys.stdout is None or sys.stderr is None:
        log_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "vlc_crash.log")
        )
        log_file = open(log_path, "w", encoding="utf-8")
        sys.stdout = log_file
        sys.stderr = log_file
        return

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
            except OSError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Siren-VLC Media Player.")
    parser.add_argument("--file", type=str, default=None)
    parser.add_argument("--baseline", type=str, default=None)
    parser.add_argument("--empty", action="store_true", help="Start without the default comparison")
    parser.add_argument("--diagnose", action="store_true", help="Report desktop and window visibility")
    parser.add_argument("--base-only", action="store_true", help="Skip neural correction in the hybrid MVP viewer")
    parser.add_argument("--decoder", choices=("pyav", "opencv"), default="pyav", help="Experimental archive viewer's software video decoder")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Experimental viewer's neural enhancement device")
    args = parser.parse_args()

    _configure_output()
    if args.diagnose:
        _report_windows_desktop()
        _schedule_window_report()

    # Add project root to path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

    from src.player.neura_probe import inspect_neura

    if args.file and not os.path.isfile(args.file):
        raise FileNotFoundError(args.file)
    if args.baseline and not os.path.isfile(args.baseline):
        raise FileNotFoundError(args.baseline)
    descriptors = [
        inspect_neura(path)
        for path in (args.file, args.baseline)
        if path and path.lower().endswith(".neura")
    ]
    packaged = any(desc.is_experimental_zip for desc in descriptors)
    has_hybrid = any(desc.is_hybrid_mvp for desc in descriptors)
    if args.base_only and not has_hybrid:
        raise ValueError("--base-only is supported only for the hybrid MVP profile")
    if args.device != "auto" and not packaged:
        raise ValueError("--device is supported only for experimental ZIP profiles")

    from src.ui.comparison_library import DEFAULT_COMPARISON
    from src.ui.main_window import launch_player_app

    file_to_load = args.file if args.file and os.path.exists(args.file) else None
    baseline_file = args.baseline if args.baseline and os.path.exists(args.baseline) else None
    default = not (file_to_load or baseline_file or args.empty) and DEFAULT_COMPARISON.available
    if default:
        file_to_load = str(DEFAULT_COMPARISON.archive)
        baseline_file = str(DEFAULT_COMPARISON.original)

    print("[Siren-VLC] Opening player on this desktop...", flush=True)
    launch_player_app(neura_path=file_to_load, baseline_path=baseline_file,
                      archive_options=(args.base_only, args.decoder, args.device), autoplay=not default)


if __name__ == "__main__":
    main()
