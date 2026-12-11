<div align="center">

# Siren-Zip

**Compact Video Archival Research &mdash; Paired with the SIREN-VLC Inspection Player**

*Can a self-contained `.neura` archive fit inside 30% of an already-compressed video's footprint while preserving its audio, timing, native resolution, and perceptual clarity?*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3572A5?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![Desktop Player](https://img.shields.io/badge/Desktop-SIREN--VLC-6157CE?style=for-the-badge)](#playback-and-export)
[![CI](https://img.shields.io/badge/CI-pytest%20offscreen-2ea44f?style=for-the-badge)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-298568?style=for-the-badge)](LICENSE)

[Quick Start](#quick-start) &middot;
[Architecture](#architecture) &middot;
[Measured Results](#measured-results) &middot;
[Playback &amp; Export](#playback-and-export) &middot;
[Repository Map](#repository-map) &middot;
[Paper &amp; Datasets](docs/paper/README.md)

</div>

---

## Why Siren-Zip Exists

High-resolution video archives sit at an awkward crossroads: keep every frame intact and storage costs balloon, or re-encode aggressively and risk losing subtle texture, audio priming, or frame-accurate timing.

**Siren-Zip** is an experimental archival workbench and offline desktop player (**SIREN-VLC**) built to test that boundary honestly. Every archive candidate is held to a single fail-closed standard: **whole-file bytes** (video, residual or neural payloads, copied audio, indexes, and SHA-256 manifests combined) must stay at or below **30% of the already-compressed source** while passing same-content numerical and visual checks ([Acceptance criteria](docs/architecture/COLD_STORAGE_CRITERIA.md)).

> [!NOTE]
> Clearing the numerical screen (`RGB PSNR >= 40 dB`, `VMAF mean >= 95`, `VMAF p5 >= 90`) qualifies a candidate for controlled viewing&mdash;it is not an automatic claim of visual transparency. On matched-size tests, conventional AV1 remains stronger than our neural residual prototype.

---

## Architecture

Siren-Zip unifies `.neura` ZIP archival profiles (`siren-sparse-residual-v1` and `siren-hybrid-mvp-v1`) alongside legacy neural containers (`NEU2` / `NEUR`), a live neural broadcaster (**Siren-Cast**), and an experimental **WebGPU** viewer behind a single probe and inspection workspace:

```mermaid
flowchart LR
    Src["Source Media (MP4 / MKV)"] --> Exp["AV1 Exporter & Audit (src/hybrid/)"]
    Exp --> ZipPkg[".neura ZIP Profiles (Sparse DCT / Hybrid MVP)"]
    ZipPkg --> Gate["Quality Gate (<=30% size, PSNR, VMAF)"]

    Src --> Train["INR Trainer & Chunker (src/training/, src/chunking/)"]
    Train --> BinPkg[".neura Binary (NEU2 / NEUR)"]

    ZipPkg --> Probe["Unified Probe (src/player/neura_probe.py)"]
    BinPkg --> Probe
    Probe --> Desktop["SIREN-VLC Desktop (src/ui/main_window.py)"]
    BinPkg --> WebGPU["WebGPU Player (web/js/app.js)"]
    Live["Siren-Cast Server (src/live/)"] -. "WebSocket Δθ" .-> Desktop
    Live -. "WebSocket Δθ" .-> WebGPU
```

---

## Measured Results

Every figure below counts **complete `.neura` archive bytes** (including container metadata and copied audio where present) against the compressed source under same-content evaluation:

| Benchmark Case | Complete Archive Size | Native RGB PSNR | VMAF (Mean / p5) | Measured Outcome &amp; Evidence |
| :--- | :---: | :---: | :---: | :--- |
| **Vidyo4** *(720p60, 2-pass libaom AV1)* | `29.17%` (`2,344,511 B`) | **42.68 dB** | **96.15** / **95.33** | Passed numerical screen ([receipt](docs/research/results/MATCHED_AV1_RESULTS_2026_11_30.md)) |
| **Johnny** *(720p60, native AV1, BT.709)* | `19.95%` (`1,327,498 B`) | **43.45 dB** | **96.02** mean | Passed at 20% &amp; 30% budgets ([receipt](docs/research/results/HELDOUT_RESULTS_2026_11_12.md)) |
| **KristenAndSara** *(720p60, native AV1, BT.709)* | `19.98%` (`1,425,374 B`) | **42.54 dB** | **96.07** mean | Passed at 20% &amp; 30% budgets ([receipt](docs/research/results/HELDOUT_RESULTS_2026_11_12.md)) |
| **Thor 4K** *(312f 2160p, 2-pass libaom AV1 + AAC)* | `25.41%` (`7,661,212 B`) | **41.17 dB** | **93.28** / **75.34** | Improved over NVENC (`89.90` VMAF), below `95` screen ([receipt](docs/research/results/ARCHIVAL_ENCODER_RESULTS_2026_11_18.md)) |
| **Boxing Practice** *(4K60, 2-pass libaom AV1)* | `29.58%` (`1,484,483 B`) | **37.99 dB** | **89.79** / **82.37** | Below numerical screen; keep original ([receipt](docs/research/results/MATCHED_AV1_RESULTS_2026_11_30.md)) |
| **Shang-Chi** *(matched-budget hybrid vs. AV1)* | `27.81%` (`2,272,045 B`) | **40.64 dB** (hybrid) | &mdash; | **Honest negative finding:** matched-size AV1 (`27.75%`) scored **42.29 dB** ([receipt](docs/research/results/MATCHED_SIZE_RESULTS.md)) |

Read the full 8-page IEEEtran manuscript in [`docs/paper/`](docs/paper/README.md) ([`main.tex`](docs/paper/main.tex)).

---

## Quick Start

**Prerequisites:** Python 3.11+ with `ffmpeg` and `ffprobe` on `PATH` for export and media auditing. Run commands from the repository root.

### 1. Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[all]"
```

For a leaner player-only install, run `pip install -e .` (see [`pyproject.toml`](pyproject.toml)).

### 2. Encode, Audit, and Launch SIREN-VLC

```powershell
# Encode a native SDR AV1 .neura archive under the 30% byte budget
.\.venv\Scripts\python.exe scripts/encode_archive.py --source local_media/clip.mp4 --output-dir runs/clip_run

# Independently audit a .neura archive against its source
siren-zip audit --source local_media/clip.mp4 --archive runs/clip_run/candidate.neura --output-dir runs/clip_audit

# Launch the offline SIREN-VLC comparison player (or double-click Open-Siren-Zip.cmd)
siren-zip play --empty
siren-zip play --file local_media/movie_trailer_4k.neura --baseline local_media/movie_trailer_4k.mkv

# Inspect container headers/manifests or start the experimental WebGPU viewer
siren-zip inspect local_media/shangchi_13s_hybrid_mvp.neura
siren-zip web
```

> [!TIP]
> Local trailers, test footage, and checkpoints are gitignored under `local_media/` and `checkpoints/`, so a fresh checkout starts cleanly in empty-player mode. Point `SIREN_COMPARISON_MANIFEST` to a JSON list of `{title, original, archive}` entries to customize the **Library** menu ([Demo Media Guide](docs/project/DEMO_MEDIA.md)).

### 3. Run the Automated Test Suite

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest -q
```

---

## Playback and Export

1. **Open or Compare** &mdash; Drop an `.mp4`, `.mkv`, or `.neura` file into SIREN-VLC, drop a matching source + archive pair together, or pick a preset from **Open &rarr; Comparison library**.
2. **Export to `.neura`** &mdash; With an eligible unrotated, constant-frame-rate, 8-bit SDR source open, choose **Export .neura**.
3. **Inspect Side by Side** &mdash; Scrub the shared timeline, switch views (`1` Split / `2` Original / `3` Archive / `C` cycle), toggle fullscreen (`F11`), toggle live telemetry (`I`), and export session reports as JSON or CSV. See [Experimental Profiles](docs/architecture/EXPERIMENTAL_PROFILES.md) for container invariants.

<details>
<summary>Preview: SIREN-VLC side-by-side comparison workspace</summary>

![SIREN-VLC compares source and archive side by side](docs/paper/images/player_comparison.jpg)

*Recorded Thor comparison from the manuscript. See clip attribution and session logs in the [movie demo report](docs/research/results/MOVIE_DEMO_RESULTS_2026_11_12.md).*

</details>

---

## Repository Map

| Directory | Purpose |
| :--- | :--- |
| [`src/`](src/) | Container I/O, `.neura` probe &amp; CLI, AV1/hybrid export, neural INR models, GPU kernels, and SIREN-VLC Qt UI |
| [`scripts/`](scripts/) | CLI entry points for encoding, independent auditing, VMAF/PSNR benchmarking, player launching, and packaging ([guide](scripts/README.md)) |
| [`tests/`](tests/) | Automated `pytest` suite covering container integrity, quality gates, safety/security checks, live streaming, and Qt sessions |
| [`datasets/`](datasets/) | Tracked benchmark acquisition manifests, provenance records, and SHA-256 checksums (no raw video binaries) |
| [`docs/`](docs/README.md) | Documentation hub: [`docs/paper/`](docs/paper/) (8-page IEEEtran LaTeX source), [`docs/research/`](docs/research/) (protocols, results, [`evidence/`](docs/research/evidence/)), and [`docs/architecture/`](docs/architecture/) |
| [`web/`](web/) | Experimental WebGPU compute-shader player (`NEU2`/`NEUR` + Siren-Cast live receiver) |
| `local_media/`, `runs/`, `checkpoints/` | Local-only gitignored workspaces for demo clips, experiment outputs, and model weights |

---

## License &amp; Media Attribution

The Siren-Zip codebase and documentation are released under the **[MIT License](LICENSE)**. Third-party copyrighted movie trailers and commercial clips used locally for offline academic benchmarking are **excluded from this repository** and remain the property of their respective rights holders; public benchmark sequences (`Johnny`, `KristenAndSara`, `FourPeople`, `ducks_take_off`, `park_joy`, `vidyo4`) are documented via manifests and SHA-256 checksums in [`datasets/`](datasets/) and the [Public Benchmark Protocol](docs/research/protocols/PUBLIC_BENCHMARK_PROTOCOL.md).
