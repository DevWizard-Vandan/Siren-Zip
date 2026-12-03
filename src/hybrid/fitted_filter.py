"""Quantized clip-fitted RGB postfilter with deterministic integer rounding."""

import cv2
import numpy as np


MODEL_ID = "rgb-3x3-q12-bias-q8-v1"
HEADER = b"FIR1"
MODEL_BYTES = 64


def encode_filter(coefficients: np.ndarray) -> bytes:
    values = np.asarray(coefficients)
    if values.shape != (3, 10) or values.dtype != np.dtype("int16"):
        raise ValueError("Expected three channels of ten int16 filter coefficients")
    return HEADER + values.astype("<i2").tobytes()


def decode_filter(blob: bytes) -> np.ndarray:
    if len(blob) != MODEL_BYTES or blob[:4] != HEADER:
        raise ValueError("Invalid fitted filter header or length")
    return np.frombuffer(blob[4:], dtype="<i2").reshape(3, 10).copy()


def apply_filter(rgb: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Replicate borders, accumulate exactly in float64, then round half up.

    Integer inputs and int16 kernels keep sums below 2**27, where float64
    represents every integer exactly. Bias uses Q8, spatial taps use Q12.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an 8-bit RGB frame")
    if coefficients.shape != (3, 10) or coefficients.dtype != np.dtype("int16"):
        raise ValueError("Invalid fitted filter coefficients")
    result = np.empty_like(rgb)
    for channel in range(3):
        taps = coefficients[channel, :9].reshape(3, 3).astype(np.float64)
        filtered = cv2.filter2D(rgb[:, :, channel], cv2.CV_64F, taps, borderType=cv2.BORDER_REPLICATE)
        filtered += int(coefficients[channel, 9]) * 16 + 2048
        result[:, :, channel] = np.clip(np.floor(filtered / 4096), 0, 255).astype(np.uint8)
    return result


def fit_filter(gram: np.ndarray, cross: np.ndarray, samples: int) -> np.ndarray:
    """Solve ridge regression for eight neighbor differences, center and bias.

    Statistics contain pixel-code-valued features, with a constant-one bias.
    Targets are source minus decoded base. Center gain is regularized too.
    """
    coefficients = np.zeros((3, 10), dtype=np.int16)
    for channel in range(3):
        regularization = np.eye(10) * samples * .01
        regularization[9, 9] = samples * 1e-6
        weights = np.linalg.solve(gram[channel] + regularization, cross[channel])
        kernel = np.insert(weights[:8], 4, 1 + weights[8] - np.sum(weights[:8]))
        quantized = np.rint(np.r_[kernel * 4096, weights[9] * 256])
        if not np.isfinite(quantized).all() or np.any(np.abs(quantized) > 32767):
            raise ValueError("Fitted filter exceeds its int16 representation")
        coefficients[channel] = quantized.astype(np.int16)
    return coefficients
