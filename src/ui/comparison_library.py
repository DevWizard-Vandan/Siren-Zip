"""Built-in and manifest-configurable comparisons for SIREN-VLC."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_ENV_VAR = "SIREN_COMPARISON_MANIFEST"


@dataclass(frozen=True)
class Comparison:
    title: str
    original: Path
    archive: Path

    @property
    def available(self) -> bool:
        return self.original.is_file() and self.archive.is_file()


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    direct = base_dir / path
    if direct.exists():
        return direct
    if base_dir == PROJECT_ROOT:
        local = base_dir / "local_media" / path
        if local.exists():
            return local
    return direct


def _comparison(title: str, original: str | Path, archive: str | Path, *, base_dir: Path = PROJECT_ROOT) -> Comparison:
    return Comparison(title, _resolve_path(original, base_dir), _resolve_path(archive, base_dir))


DEFAULT_COMPARISON = _comparison("Movie Trailer · 4K", "movie_trailer_4k.mkv", "movie_trailer_4k.neura")
BUILTIN_COMPARISONS: Tuple[Comparison, ...] = (
    DEFAULT_COMPARISON,
    _comparison("Spider-Man: Across the Spider-Verse · Demo", "Spider-Man_Trailer.mp4", "demo_production/Spider-Man_Trailer.neura"),
    _comparison("Avengers: Doomsday · Full trailer", "Doomsday_Trailer.mkv", "Doomsday_Trailer.neura"),
    _comparison("Shang-Chi · AV1 reference", "13 secs test video.mkv", "shangchi_13s_av1_1080_reference.neura"),
    _comparison("Shang-Chi · Neural hybrid", "13 secs test video.mkv", "shangchi_13s_hybrid_mvp.neura"),
    _comparison(
        "Thor · Wakanda entry",
        Path.home() / "Downloads" / "Thor Arrives In Wakanda.mp4",
        "runs/archival_encoder_2026_11_12/Thor_archival_libaom_timeline_v5.neura",
    ),
    _comparison(
        "Fast action · 1080p",
        "project dataset videos/02_fast_action.mp4",
        "runs/rate_sweep_2026_10_09/02_fast_action/15pct/av1/02_fast_action_av1_bt709.neura",
    ),
    _comparison(
        "Vidyo4 · 60 FPS",
        "datasets/quality_holdout_2026_11_18/vidyo4_720p_60fps.reference.mp4",
        "runs/eri_matched_2026_11_30/vidyo4/attempt_2/candidate.neura",
    ),
    _comparison(
        "Johnny · 60 FPS",
        "datasets/heldout_2026_11_12/Johnny_bt709_interpretation.ffv1.mkv",
        "runs/heldout_2026_11_12/Johnny/20pct/Johnny_av1.neura",
    ),
)


def load_comparisons(manifest_path: str | Path | None = None) -> Tuple[Comparison, ...]:
    """Load built-in comparisons plus any entries defined in a JSON manifest."""
    resolved = manifest_path or os.environ.get(MANIFEST_ENV_VAR)
    if not resolved:
        return BUILTIN_COMPARISONS

    manifest = Path(resolved).expanduser()
    if not manifest.is_file():
        return BUILTIN_COMPARISONS

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Comparison manifest must be a JSON list of {title, original, archive} objects.")

    base_dir = manifest.parent
    custom = tuple(
        _comparison(str(entry["title"]), entry["original"], entry["archive"], base_dir=base_dir)
        for entry in payload
    )
    return custom + BUILTIN_COMPARISONS


COMPARISONS: Tuple[Comparison, ...] = load_comparisons()
