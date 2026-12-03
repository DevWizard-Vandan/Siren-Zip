"""CFR indexed software decoding for the reference viewer using PyAV.

Uses FFmpeg's available default decoder (libdav1d for local AV1 builds).
Legacy research audits keep their explicit OpenCV path. This adapter does not claim
hardware acceleration, HDR rendering, or support for arbitrary VFR media.
"""
from fractions import Fraction
from pathlib import Path
import av
import cv2

LEGACY_RGB = "opencv-bt601-compatibility"
BT709_RGB = "bt709-limited-to-full-rgb-v1"
BT709_COLOR = {"matrix": "bt709", "range": "limited", "primaries": "bt709",
               "transfer": "bt709", "pixel_format": "yuv420p", "rgb_contract": BT709_RGB}


def validate_bt709_frame(frame):
    """Require explicit 8-bit SDR tags; never guess a matrix or tone-map HDR."""
    if (frame.format.name != "yuv420p" or frame.colorspace != 1 or frame.color_range != 1
            or frame.color_primaries != 1 or frame.color_trc != 1):
        raise ValueError("BT.709 RGB contract requires tagged limited-range 8-bit SDR BT.709 yuv420p")


def frame_to_bgr(frame, rgb_contract):
    if rgb_contract == BT709_RGB:
        validate_bt709_frame(frame)
        # This converts matrix/range only, retaining the SDR transfer function.
        return frame.to_ndarray(format="bgr24", src_colorspace="ITU709",
                                src_color_range="MPEG", dst_color_range="JPEG")
    if rgb_contract != LEGACY_RGB:
        raise ValueError("Unsupported RGB decoding contract")
    return frame.to_ndarray(format="bgr24", src_colorspace="ITU601")


class PyAVCapture:
    def __init__(self, path: Path, frames: int, fps: Fraction, threads: int = 4, rgb_contract: str = LEGACY_RGB):
        if rgb_contract not in (LEGACY_RGB, BT709_RGB):
            raise ValueError("Unsupported RGB decoding contract")
        self.rgb_contract = rgb_contract
        self.container = av.open(str(path))
        try:
            self.stream = self.container.streams.video[0]
            self.fps = Fraction(fps)
            if self.stream.average_rate is None or abs(float(self.stream.average_rate / self.fps) - 1) > .001:
                raise ValueError("Player requires the recorded constant frame rate")
            self.frames = frames
            self.start = (self.stream.start_time or 0) * self.stream.time_base
            self.stream.codec_context.thread_count = threads
            self.codec = self.stream.codec_context.name
            self.width, self.height = self.stream.width, self.stream.height
            self.decoder = iter(self.container.decode(self.stream))
            self.position = 0
            self.closed = False
        except BaseException:
            self.container.close()
            raise

    def isOpened(self):
        return not self.closed

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.width, cv2.CAP_PROP_FRAME_HEIGHT: self.height,
                cv2.CAP_PROP_FPS: float(self.fps), cv2.CAP_PROP_FRAME_COUNT: self.frames,
                cv2.CAP_PROP_POS_FRAMES: self.position}.get(prop, 0)

    def set(self, prop, value):
        if self.closed or prop != cv2.CAP_PROP_POS_FRAMES or value != int(value) or not 0 <= value < self.frames:
            return False
        index = int(value)
        timestamp = int((self.start + Fraction(index, 1) / self.fps) / self.stream.time_base)
        self.container.seek(timestamp, stream=self.stream, backward=True, any_frame=False)
        self.decoder = iter(self.container.decode(self.stream))
        self.position = index
        return True

    def read_frame(self):
        if self.closed or self.position >= self.frames:
            return None
        for frame in self.decoder:
            if frame.pts is None:
                raise ValueError("Player needs presentation timestamps for aligned seeking")
            coordinate = (frame.pts * self.stream.time_base - self.start) * self.fps
            index = round(coordinate)
            if abs(float(coordinate - index)) > .15:
                raise ValueError("Video timestamps differ from the recorded constant frame rate")
            if index < self.position:
                continue
            if index != self.position:
                raise ValueError(f"Decoder skipped requested frame {self.position}; got {index}")
            if self.rgb_contract == BT709_RGB:
                validate_bt709_frame(frame)
            self.position += 1
            return frame
        return None

    def read(self):
        frame = self.read_frame()
        if frame is None:
            return False, None
        # Legacy models/residuals retain their fitted BT.601 sample contract.
        # Version 3 explicitly selects BT.709 conversion for newly fitted data.
        return True, frame_to_bgr(frame, self.rgb_contract)

    def grab(self):
        return self.read_frame() is not None

    def release(self):
        if not self.closed:
            self.closed = True
            self.decoder = None
            self.container.close()
