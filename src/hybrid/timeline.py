"""Versioned rational video start offset; copied audio remains at time zero."""
from fractions import Fraction


def timeline_fields(offset):
    if isinstance(offset, bool) or not isinstance(offset, (int, Fraction)):
        raise ValueError("Video start must be an exact integer or Fraction")
    offset = Fraction(offset)
    if not 0 <= offset <= 60 or offset.denominator > 1_000_000_000:
        raise ValueError("Unsupported video start offset")
    return {"video_start_num": offset.numerator, "video_start_den": offset.denominator}


def video_start(manifest):
    if manifest.get("version") not in (5, 6):
        if "timeline" in manifest:
            raise ValueError("Legacy profile must not silently ignore a timeline")
        return Fraction(0)
    fields = manifest.get("timeline")
    if not isinstance(fields, dict) or set(fields) != {"video_start_num", "video_start_den"}:
        raise ValueError("Missing or unsupported timeline")
    num, den = fields["video_start_num"], fields["video_start_den"]
    if type(num) is not int or type(den) is not int or den <= 0:
        raise ValueError("Invalid rational video start")
    offset = Fraction(num, den)
    if fields != timeline_fields(offset):
        raise ValueError("Timeline must use a canonical rational offset")
    return offset
