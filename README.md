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
[Playback & Export](#playback-and-export) &middot;
[Archive Formats](#the-neura-format-family) &middot;
[Measured Results](#measured-results) &middot;
[Documentation](docs/README.md)

</div>

---

## Why Siren-Zip Exists

High-resolution video archives sit at an awkward crossroads: keep every frame intact and storage bills balloon, or re-encode aggressively and risk losing subtle texture, audio priming, or frame-accurate timing.

**Siren-Zip** is an experimental laboratory and desktop workbench built to test that boundary honestly. Every archive candidate is held to a single fail-closed standard: **whole-file bytes** (video, residual or neural payloads, audio, indexes, and manifests combined) must stay at or below **30% of the already-compressed source** while passing same-content numerical and visual checks ([Acceptance criteria](docs/architecture/COLD_STORAGE_CRITERIA.md)).

> [!NOTE]
> A result that clears the numerical screen qualifies for controlled viewing—not an automatic claim of visual transparency. Conventional AV1 baselines remain strong, and a general neural compression advantage remains an active research target.

---

## Architecture

Siren-Zip unifies two distinct `.neura` archival lineages behind a single inspection workspace (**SIREN-VLC**), alongside a live neural broadcaster (**Siren-Cast**) and an experimental **WebGPU** player:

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

## Quick Start

**Prerequisites:** Python 3.11+ with `ffmpeg` and `ffprobe` on `PATH` for export and media auditing. Run commands from the repository root.

### 1. Prepare Your Environment

Choose a full research environment or a leaner install profile defined in [`pyproject.toml`](pyproject.toml):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[all]"
```

<details>
<summary>Alternative install profiles (<code>requirements.txt</code> or lightweight player-only)</summary>

```powershell
# Lightweight desktop player & ZIP archive verification only
.\.venv\Scripts\python.exe -m pip install -e .

# Traditional full requirements install
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

</details>

### 2. Launch SIREN-VLC or Use the Unified CLI

Double-click **[Open-Siren-Zip.cmd](Open-Siren-Zip.cmd)** in File Explorer (which opens the default 4K trailer comparison paused on frame 1 when those local files exist), or drive workflows from the terminal:

```powershell
# Unified CLI (available after pip install -e .)
siren-zip play --empty
siren-zip play --file movie_trailer_4k.neura --baseline movie_trailer_4k.mkv
siren-zip inspect shangchi_13s_hybrid_mvp.neura
siren-zip web

# Or invoke scripts directly without editable install
.\.venv\Scripts\python.exe scripts/launch_vlc.py --empty
```

> [!TIP]
> Local trailers and benchmark footage stay out of Git, so a fresh checkout starts cleanly in empty-player mode. Point `SIREN_COMPARISON_MANIFEST` to a JSON list of `{title, original, archive}` entries to customize the **Library** menu—see [Demo Media & Outputs](docs/project/DEMO_MEDIA.md).

---

## Playback and Export

1. **Open or Compare** &mdash; Drop an `.mp4`, `.mkv`, or `.neura` file into SIREN-VLC, drop a matching source + archive pair together, or pick a preset from **Open &rarr; Comparison library**.
2. **Export to `.neura`** &mdash; With an eligible MP4/MKV open, choose **Export .neura**. Pick quality, speed, and encoder (**Automatic** prefers NVIDIA AV1 hardware encoding and falls back to `libaom` software AV1). Progress updates live and supports clean cancellation.
3. **Inspect Side by Side** &mdash; Select **Open comparison** when export finishes. Scrub the shared timeline, toggle panes (`1` / `2` / `3`), listen to independent audio tracks, and export telemetry snapshots as JSON or CSV.

> [!IMPORTANT]
> Export currently accepts unrotated, constant-frame-rate, 8-bit SDR sources with either no audio or a single AAC/Opus track. Read the [profile reference](docs/architecture/EXPERIMENTAL_PROFILES.md) for container invariants and decoder details.

| Action | Shortcut / Control |
| :--- | :--- |
| Play or pause | **Space** |
| Seek along timeline | Timeline slider or **Left** / **Right** |
| Toggle fullscreen | **F11** or double-click video |
| Reveal controls in fullscreen | Move pointer to top or bottom edge |
| Switch Split / Original / Archive view | **1**, **2**, or **3** (or **C** to cycle) |
| Toggle live telemetry dashboard | **I** |
| Exit fullscreen | **Esc** |

<details>
<summary>Preview: SIREN-VLC side-by-side comparison workspace</summary>

![SIREN-VLC compares source and archive side by side](docs/siren_zip_paper/images/player_comparison.jpg)

*Recorded Thor comparison from the manuscript. See clip attribution and session logs in the [movie demo report](docs/research/results/MOVIE_DEMO_RESULTS_2026_11_12.md).*

</details>

---

## The `.neura` Format Family

| Profile | Container | Video Representation | Audio &amp; Extras | Status |
| :--- | :--- | :--- | :--- | :--- |
| **`siren-sparse-residual-v1`** (v1&ndash;v6) | ZIP + SHA-256 manifest | AV1 / H.264 MP4 base + `SPR1` Zstd 16&times;16 DCT records | Copied Opus (`.opus`/`.mka`), AAC (`.m4a`), or none | Active archival research |
| **`siren-hybrid-mvp-v1`** | ZIP + SHA-256 manifest | H.264 MP4 base + `ResidualEnhancer` NPZ (`&le;100 KB`) | Copied Opus/Ogg + 1-bit-per-frame gate | Experimental hybrid |
| **`NEU2` (v2 / v3)** | 128B binary header + `mmap` | Multi-chunk INT8 quantized Spatio-Temporal SIREN GOPs | Multiplexed AAC / Opus / MP3 / PCM + HDR metadata | Legacy neural + WebGPU |
| **`NEUR` (v1)** | Binary header + payload | Single-chunk quantized SIREN video field | &mdash; | Legacy prototype |

---

## Measured Results

Every figure below counts **all archive bytes** against the compressed source under same-content evaluation:

| Benchmark Case | Complete Archive Size | Measured Outcome &amp; Evidence |
| :--- | :---: | :--- |
| **Local 4K trailer demo** | `16.52 MiB` from `126.02 MiB` | **86.89% smaller** (visual fidelity not yet scored) |
| **Vidyo4 preview** *(2-pass AV1)* | `29.17%` of source | **42.68 dB** native RGB PSNR &middot; **96.15** mean VMAF (`95.33` p5) &mdash; *passed numerical screen* |
| **Boxing Practice 4K60** *(2-pass AV1)* | `29.58%` of source | **37.99 dB** native RGB PSNR &middot; **89.79** mean VMAF (`82.37` p5) &mdash; *below picture thresholds* |
| **Shang-Chi** *(matched budget)* | `27.81%` of source (hybrid) | **40.64 dB** native RGB PSNR (hybrid) vs. **42.29 dB** (matched-budget AV1 control) |

Explore deeper numbers in the [matched-size AV1 follow-up](docs/research/results/MATCHED_AV1_RESULTS_2026_11_30.md), [hybrid comparison](docs/research/results/MATCHED_SIZE_RESULTS.md), and [IEEE-style manuscript](docs/siren_zip_paper/main.tex).

---

## Repository Map

| Directory | Purpose |
| :--- | :--- |
| [`src/`](src/) | Container I/O, `.neura` probe &amp; CLI, AV1/hybrid export, neural INR models, GPU kernels, and SIREN-VLC UI |
| [`scripts/`](scripts/) | 85 entry points for desktop/web launch, encoding, media auditing, benchmarks, and packaging |
| [`tests/`](tests/) | Regression &amp; integration tests for containers, quality gates, live streaming, and Qt sessions |
| [`web/`](web/) | Experimental WebGPU compute-shader player (`NEU2`/`NEUR` + Siren-Cast live receiver) |
| [`docs/`](docs/README.md) | Curated documentation hub, protocols, measured results, jury runbooks, and LaTeX paper |
| [`datasets/`](datasets/) | Benchmark acquisition records, hashes, and manifests (large media remains local) |
| [`checkpoints/`](checkpoints/) &amp; [`samples/legacy/`](samples/legacy/) | Reference neural weights and a tracked legacy `.neura` container |

Run the automated test suite offscreen:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest -q
```

---

<div align="center">

Licensed under the [MIT License](LICENSE). See the [public benchmark protocol](docs/research/protocols/PUBLIC_BENCHMARK_PROTOCOL.md) for media provenance.

</div>
