"""Offscreen playback/seek check, including paired decoded frame identity."""
import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import QApplication
from scripts.play_hybrid_mvp import HybridWindow
from scripts.benchmark_matched_size import save_json
from fractions import Fraction
from src.hybrid.media_capture import BT709_RGB, LEGACY_RGB, PyAVCapture


def wait_for(app, window, predicate, seconds=20):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        app.processEvents()
        if window.decoder.error:
            raise RuntimeError(window.decoder.error)
        if window.audio.error() != QMediaPlayer.NoError:
            raise RuntimeError(window.audio.errorString())
        if predicate():
            return
        time.sleep(.005)
    raise RuntimeError("Player condition timed out")


def image_rgb(picture):
    raw = np.frombuffer(picture.constBits(), dtype=np.uint8).reshape(picture.height(), picture.bytesPerLine())
    return raw[:, :picture.width() * 3].reshape(picture.height(), picture.width(), 3).copy()


def smoke(app, archive, source):
    window = HybridWindow(archive, baseline=source)
    try:
        window.show()
        wait_for(app, window, lambda: window.current_index >= 2 and hasattr(window, "reference_picture"))
        window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier))
        assert not window.playing
        before = window.current_index
        window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Right, Qt.NoModifier))
        expected = min(window.video["frames"] - 1, before + round(5 * window.fps))
        wait_for(app, window, lambda: window.current_index == expected)
        assert window.current_index == expected
        # Paused seeks must show the requested decoded source/reconstruction,
        # not a nearby keyframe or a stale frame from the previous generation.
        base = window.reader.open_capture()
        contract = getattr(window.reader, "rgb_contract", LEGACY_RGB)
        reference = (PyAVCapture(source, window.video["frames"], Fraction(window.video["fps_num"], window.video["fps_den"]),
                                 rgb_contract=contract) if contract == BT709_RGB else cv2.VideoCapture(str(source)))
        try:
            assert base.set(cv2.CAP_PROP_POS_FRAMES, expected)
            assert reference.set(cv2.CAP_PROP_POS_FRAMES, expected)
            ok, bgr = base.read(); ok_ref, ref = reference.read()
            assert ok and ok_ref
            reconstructed = window.reader.reconstruct(expected, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), window.model, window.device)
            assert np.array_equal(image_rgb(window.picture), reconstructed)
            assert np.array_equal(image_rgb(window.reference_picture), cv2.cvtColor(ref, cv2.COLOR_BGR2RGB))
        finally:
            base.release(); reference.release()
        result = {"archive": str(archive), "source": str(source), "decoder": "PyAV", "rgb_contract": contract,
                  "paired_images": True, "pause": True, "seek_frame": expected, "seek_images_identical_to_contract_audit": True,
                  "audio_error": window.audio.errorString(), "audio_present": window.reader.audio_path is not None}
    finally:
        window.close()
        app.processEvents()
        assert not window.decoder.is_alive()
    result["worker_stopped"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/native_corrections_2026_10_02/player_decoder_smoke.json"))
    parser.add_argument("--file", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    if (args.file is None) != (args.baseline is None):
        raise ValueError("Provide both --file and --baseline for a single-case check")
    cases = [("shangchi_13s_hybrid_mvp.neura", "13 secs test video.mkv"),
             ("shangchi_13s_av1_1080_reference.neura", "13 secs test video.mkv"),
             ("runs/native_corrections_2026_10_02/01_faces_speech/sparse_native/01_faces_speech_sparse_native.neura", "project dataset videos/01_faces_speech.mp4"),
             ("runs/public_smoke_h264_2026_10_02/FourPeople/h264/FourPeople_h264.neura", "datasets/public_smoke_2026_10_02/FourPeople_first120.ffv1.mkv")]
    if args.file is not None:
        cases = [(args.file, args.baseline)]
    app = QApplication([])
    results = [smoke(app, root / archive, root / source) for archive, source in cases]
    save_json(args.output, {"results": results, "limitations": "Offscreen functional check; not desktop visibility, listening or end-to-end throughput validation"})
    print(json.dumps(results, indent=2))
