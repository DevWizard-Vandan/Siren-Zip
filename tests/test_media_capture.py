"""Seek alignment, fractional timestamps and RGB compatibility contracts."""
from fractions import Fraction
import shutil
import subprocess
import cv2
import numpy as np
import pytest
from src.hybrid.media_capture import BT709_RGB, PyAVCapture, frame_to_bgr, validate_bt709_frame


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg required for media integration checks")
    path = tmp_path_factory.mktemp("capture") / "fractional_bframes.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30000/1001",
                    "-frames:v", "28", "-c:v", "libx264", "-g", "9", "-bf", "3", "-pix_fmt", "yuv420p",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
                    "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709", str(path)], check=True)
    return path


def test_bframe_seek_and_grab_match_all_sequential_frames(source):
    capture = PyAVCapture(source, 28, Fraction(30000, 1001))
    opencv = cv2.VideoCapture(str(source))
    expected = []
    try:
        for index in range(28):
            ok, frame = capture.read()
            ok_cv, reference = opencv.read()
            assert ok and ok_cv
            # Tagged HD color must not silently change the established RGB
            # contract when moving the viewer to another decoder library.
            assert np.array_equal(frame, reference)
            expected.append(frame)
        assert capture.read() == (False, None)
        for index in (17, 3, 25, 0, 8, 27):
            assert capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            assert ok and np.array_equal(frame, expected[index])
        assert capture.set(cv2.CAP_PROP_POS_FRAMES, 10)
        assert capture.grab() and capture.grab()
        ok, frame = capture.read()
        assert ok and np.array_equal(frame, expected[12])
        assert not capture.set(cv2.CAP_PROP_POS_FRAMES, -1)
        assert not capture.set(cv2.CAP_PROP_POS_FRAMES, 28)
        assert not capture.set(cv2.CAP_PROP_POS_FRAMES, 3.5)
    finally:
        capture.release()
        opencv.release()
    assert not capture.isOpened()
    assert capture.read() == (False, None)


def test_reject_incorrect_recorded_frame_rate(source):
    with pytest.raises(ValueError, match="recorded constant frame rate"):
        PyAVCapture(source, 28, Fraction(25))


def test_bt709_all_frames_and_seek_match_independent_ffmpeg(source):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(source),
                                   "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bilinear",
                                   "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"])
    expected = np.frombuffer(raw, np.uint8).reshape(28, 72, 128, 3)
    capture = PyAVCapture(source, 28, Fraction(30000, 1001), rgb_contract=BT709_RGB)
    legacy = cv2.VideoCapture(str(source))
    try:
        for reference in expected:
            ok, frame = capture.read()
            assert ok and np.array_equal(frame, reference)
        assert capture.read() == (False, None)
        for index in (17, 0, 27, 3):
            assert capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            assert ok and np.array_equal(frame, expected[index])
        ok, old = legacy.read()
        assert ok and not np.array_equal(old, expected[0])
    finally:
        capture.release()
        legacy.release()


@pytest.mark.parametrize("property,value", [("colorspace", 5), ("color_range", 2),
                                           ("color_primaries", 9), ("color_trc", 18), ("colorspace", 2)])
def test_bt709_rejects_wrong_missing_and_hdr_tags(property, value):
    import av
    frame = av.VideoFrame(32, 32, "yuv420p")
    frame.colorspace = frame.color_range = frame.color_primaries = frame.color_trc = 1
    setattr(frame, property, value)
    with pytest.raises(ValueError, match="tagged limited-range 8-bit SDR"):
        validate_bt709_frame(frame)


def test_bt709_rejects_ten_bit_even_when_tagged_sdr():
    import av
    frame = av.VideoFrame(32, 32, "yuv420p10le")
    frame.colorspace = frame.color_range = frame.color_primaries = frame.color_trc = 1
    with pytest.raises(ValueError, match="8-bit SDR"):
        validate_bt709_frame(frame)


@pytest.mark.parametrize("y,u,v", [(16, 128, 128), (235, 128, 128), (81, 90, 240),
                                 (145, 54, 34), (41, 240, 110)])
def test_bt709_black_white_and_color_samples_against_matrix_equations(y, u, v):
    import av
    frame = av.VideoFrame(32, 32, "yuv420p")
    frame.colorspace = frame.color_range = frame.color_primaries = frame.color_trc = 1
    for plane, value in zip(frame.planes, (y, u, v)):
        plane.update(bytes([value]) * plane.buffer_size)
    luma = (y - 16) * 255 / 219
    cb, cr = (u - 128) * 255 / 224, (v - 128) * 255 / 224
    # Independent BT.709 inverse-matrix equations in B,G,R channel order.
    reference = np.clip(np.rint([luma + 1.8556 * cb,
                                luma - .187324 * cb - .468124 * cr,
                                luma + 1.5748 * cr]), 0, 255)
    actual = frame_to_bgr(frame, BT709_RGB)
    assert np.max(np.abs(actual.astype(np.float64) - reference)) <= 2
