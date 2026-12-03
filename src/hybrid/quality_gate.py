"""Fail-closed numerical screen for independently audited native SDR archives.

Passing this policy is not a perceptual-transparency or physical-sync claim.
The caller must obtain the evidence from actual decoding, not user assertions.
"""
from dataclasses import asdict, dataclass
import math
import re

from src.hybrid.media_capture import BT709_RGB
from src.hybrid.timeline import timeline_fields, video_start


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class QualityPolicy:
    max_source_ratio: float = .30
    min_rgb_psnr_db: float = 40.0
    min_mean_vmaf: float = 95.0
    min_p5_vmaf: float = 90.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not _finite_number(value):
                raise ValueError(f"Policy {name} must be finite")
        if not 0 < self.max_source_ratio <= 1:
            raise ValueError("Storage ratio must be in (0, 1]")
        if self.min_rgb_psnr_db < 0 or not 0 <= self.min_p5_vmaf <= self.min_mean_vmaf <= 100:
            raise ValueError("Invalid quality thresholds")


def evaluate_quality(source, manifest, archive_bytes, archive_sha256, audit, perceptual,
                     source_free_rgb_sha256, policy=QualityPolicy()):
    """Consume fresh or hash-verified evidence; a missing check never passes."""
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)

    def metric_at_least(value, minimum):
        return _finite_number(value) and value >= minimum

    source_bytes = source.get("bytes")
    valid_sizes = (type(source_bytes) is int and source_bytes > 0
                   and type(archive_bytes) is int and archive_bytes > 0)
    ceiling = math.floor(source_bytes * policy.max_source_ratio) if valid_sizes else None
    check("complete_storage_budget", valid_sizes and archive_bytes <= ceiling)
    digest_pattern = r"[0-9a-f]{64}"
    valid_source = isinstance(source.get("sha256"), str) and re.fullmatch(digest_pattern, source["sha256"])
    valid_archive = isinstance(archive_sha256, str) and re.fullmatch(digest_pattern, archive_sha256)
    config = perceptual.get("config", {})
    check("source_identity", valid_source and manifest.get("source_sha256") == source["sha256"]
          and config.get("source_sha256") == source["sha256"])
    check("archive_identity", valid_archive and config.get("archive_sha256") == archive_sha256)
    video, expected = manifest.get("video", {}), source.get("video", {})
    fields = ("width", "height", "frames", "fps_num", "fps_den")
    valid_video = all(type(expected.get(k)) is int and expected[k] > 0 for k in fields)
    check("native_geometry_and_rate", valid_video and all(type(video.get(k)) is int and video[k] == expected[k] for k in fields)
          and config.get("geometry") == video and config.get("native") == [expected.get("width"), expected.get("height")])
    check("every_frame_audited", valid_video and type(audit.get("frames")) is int and audit["frames"] == expected["frames"]
          and type(config.get("frames")) is int and config["frames"] == expected["frames"]
          and audit.get("native_dimensions") == {k: expected[k] for k in ("width", "height")})
    check("explicit_bt709_contract", config.get("rgb_contract") == BT709_RGB
          and manifest.get("color", {}).get("rgb_contract") == BT709_RGB)
    audio_count = source.get("audio_tracks")
    audio_ok = (audio_count == 0 and manifest.get("audio_codec") == "none" and audit.get("audio_identical") is None
                or audio_count == 1 and manifest.get("audio_codec") == source.get("archive_audio_codec")
                and audit.get("audio_identical") is True)
    check("all_audio_preserved", type(audio_count) is int and audio_count in (0, 1) and audio_ok)
    check("supported_track_layout", source.get("track_layout_supported") is True)
    check("supported_original_timing", source.get("timing_supported") is True
          and source.get("timeline") == timeline_fields(video_start(manifest))
          and (audio_count == 0 or audit.get("archive_audio_start") == "0"))
    decoded_sha = perceptual.get("reconstructed_rgb_sha256")
    check("independent_source_free_decode", isinstance(decoded_sha, str)
          and re.fullmatch(digest_pattern, decoded_sha) and source_free_rgb_sha256 == decoded_sha)
    quality = audit.get("quality", {}).get("corrected_native", {})
    check("pooled_rgb_psnr", metric_at_least(quality.get("global_rgb_psnr_db"), policy.min_rgb_psnr_db))
    check("mean_vmaf", metric_at_least(perceptual.get("vmaf_mean"), policy.min_mean_vmaf)
          and perceptual["vmaf_mean"] <= 100)
    check("fifth_percentile_vmaf", metric_at_least(perceptual.get("vmaf_p5"), policy.min_p5_vmaf)
          and perceptual["vmaf_p5"] <= 100)
    return {"meets_numeric_screen": all(checks.values()), "checks": checks,
            "failed_checks": [name for name, passed in checks.items() if not passed],
            "policy": asdict(policy), "complete_byte_ceiling": ceiling,
            "subjective_transparency": "not established by this numerical screen",
            "physical_av_sync": "not measured; timing gate only checks supported input offsets"}
