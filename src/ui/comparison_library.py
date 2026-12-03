"""Built-in comparisons use the exact media from the project benchmarks."""

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Comparison:
    title: str
    original: Path
    archive: Path

    @property
    def available(self):
        return self.original.is_file() and self.archive.is_file()


def _comparison(title, original, archive):
    return Comparison(title, PROJECT_ROOT / original, PROJECT_ROOT / archive)


DEFAULT_COMPARISON = _comparison("Movie Trailer · 4K", "movie_trailer_4k.mkv", "movie_trailer_4k.neura")
COMPARISONS = (
    DEFAULT_COMPARISON,
    _comparison("Avengers: Doomsday · Full trailer", "Doomsday_Trailer.mkv", "Doomsday_Trailer.neura"),
    _comparison("Shang-Chi · AV1 reference", "13 secs test video.mkv", "shangchi_13s_av1_1080_reference.neura"),
    _comparison("Shang-Chi · Neural hybrid", "13 secs test video.mkv", "shangchi_13s_hybrid_mvp.neura"),
    _comparison("Thor · Wakanda entry", Path.home() / "Downloads" / "Thor Arrives In Wakanda.mp4",
                "runs/archival_encoder_2026_11_12/Thor_archival_libaom_timeline_v5.neura"),
    _comparison("Fast action · 1080p", "project dataset videos/02_fast_action.mp4",
                "runs/rate_sweep_2026_10_09/02_fast_action/15pct/av1/02_fast_action_av1_bt709.neura"),
    _comparison("Vidyo4 · 60 FPS", "datasets/quality_holdout_2026_11_18/vidyo4_720p_60fps.reference.mp4",
                "runs/eri_matched_2026_11_30/vidyo4/attempt_2/candidate.neura"),
    _comparison("Johnny · 60 FPS", "datasets/heldout_2026_11_12/Johnny_bt709_interpretation.ffv1.mkv",
                "runs/heldout_2026_11_12/Johnny/20pct/Johnny_av1.neura"),
)
