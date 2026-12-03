# Siren-Zip

**A research prototype for compact video archives, with an integrated desktop player for conversion and side-by-side inspection.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3572A5)](requirements.txt)
[![Desktop player](https://img.shields.io/badge/Desktop-SIREN--VLC-6157CE)](#open-the-player)
[![MIT license](https://img.shields.io/badge/License-MIT-298568)](LICENSE)

[Quick start](#quick-start) · [Playback and export](#playback-and-export) · [Measured results](#measured-results) · [Repository map](#repository-map) · [Documentation](docs/README.md)

## The project

High-resolution video archives must balance storage cost with the ability to retrieve and inspect the footage. Siren-Zip tests whether a self-contained **.neura** archive can use at most **30% of the already-compressed source's storage** while preserving its audio, native resolution, timing, and perceptual picture quality.

The prototype covers conventional AV1 payloads, experimental AV1-plus-neural corrections, and older neural formats. **SIREN-VLC** opens the supported archives directly, converts compatible MP4/MKV sources, and presents a synchronized comparison. The research uses full archive byte counts and same-content comparisons. A result that meets the numerical screen qualifies for controlled viewing. Visual equivalence and a general neural compression advantage remain research goals. [Acceptance criteria](docs/architecture/COLD_STORAGE_CRITERIA.md)

## Quick start

Use Python 3.11 and install FFmpeg and FFprobe on PATH for export and media auditing. Run commands from the repository root.

### Prepare the Windows environment

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

### Open the player

Double-click **[Open-Siren-Zip.cmd](Open-Siren-Zip.cmd)** in File Explorer. If both local 4K trailer files are present, the player opens that comparison paused at the first frame. You can also launch the player from PowerShell.

~~~powershell
.\.venv\Scripts\python.exe scripts/launch_vlc.py --empty
.\.venv\Scripts\python.exe scripts/launch_vlc.py --file movie_trailer_4k.neura --baseline movie_trailer_4k.mkv
~~~

The trailer inputs and other local media are kept out of Git. A fresh checkout starts with an empty player. You can open any supported local video and export your own comparison pair. The built-in library enables a pair when both of its files are available. [Demo file locations](docs/project/DEMO_MEDIA.md)

## Playback and export

1. Open an MP4, MKV, or supported .neura. For side-by-side playback, choose **Open → Comparison library**, or drop the two matching files into the window.
2. With an eligible MP4 or MKV open, choose **Export .neura**. Set the output path, quality, and encoder. **Automatic** tries NVIDIA AV1 and falls back to libaom software AV1 where needed. The dialog reports progress and supports cancellation.
3. Select **Open comparison** on completion. Play, seek, or switch between views on the shared timeline. Each pane has independent audio controls.

Export supports unrotated, constant-frame-rate, 8-bit SDR sources with one AAC or Opus track or no audio. Source audio and decoded frame timing are checked when applicable. Export time depends on the encoder, settings, and source. The [profile reference](docs/architecture/EXPERIMENTAL_PROFILES.md) covers the experimental formats and decoder requirements.

| Action | Control |
| --- | --- |
| Play or pause | **Space** |
| Seek | Timeline or arrow keys |
| Enter fullscreen | **F11** or double-click the video |
| Reveal controls in fullscreen | Move the pointer to the top or bottom edge |
| Show comparison, source, or archive | **1**, **2**, or **3** |
| Toggle live metrics | **I** |
| Exit fullscreen | **Esc** |

The dashboard shows complete file sizes, metadata, observed paint FPS, dropped frames, decode and rendering timings, and the difference between the two painted frame timestamps. Declared source FPS comes from media metadata. Observed FPS comes from Qt paints, before physical display scanout. Session measurements can be exported as JSON or CSV.

<details>
<summary>See a recorded player comparison</summary>

![SIREN-VLC compares source and archive side by side](docs/siren_zip_paper/images/player_comparison.jpg)

*Recorded Thor comparison from the manuscript. See the clip attribution and measurements in the [movie demo report](docs/research/results/MOVIE_DEMO_RESULTS_2026_11_12.md).*

</details>

## Measured results

| Case | Complete archive size | What the evidence supports |
| --- | ---: | --- |
| Local 4K trailer demo | 16.52 MiB from 126.02 MiB | 86.89% smaller. Picture fidelity has yet to be scored. |
| Vidyo4 preview, two-pass AV1 | 29.17% of source | 42.68 dB native RGB PSNR, mean VMAF 96.15, fifth percentile 95.33. Passed the numerical picture screen. |
| Boxing Practice 4K60 preview, two-pass AV1 | 29.58% of source | 37.99 dB native RGB PSNR, mean VMAF 89.79, fifth percentile 82.37. Below the picture thresholds. |
| Shang-Chi, matched-size experiment | 27.81% of source for the hybrid | 40.64 dB native RGB PSNR for the hybrid and 42.29 dB for the matched-budget AV1 control. |

[Matched-size AV1 follow-up](docs/research/results/MATCHED_AV1_RESULTS_2026_11_30.md) · [Hybrid comparison](docs/research/results/MATCHED_SIZE_RESULTS.md) · [IEEE-style manuscript source](docs/siren_zip_paper/main.tex)

## Repository map

| Path | Contents |
| --- | --- |
| [src/](src/) | Container I/O, encoding and audit pipelines, model code, and desktop player |
| [scripts/](scripts/) | Entry points for playback, encoding, media preparation, benchmarks, and packaging |
| [tests/](tests/) | Container, archive, media, playback, and research regression tests |
| [web/](web/) | Experimental WebGPU player and sample catalog |
| [docs/](docs/README.md) | Player guides, architecture, protocols, results, and manuscript sources |
| [datasets/](datasets/) | Benchmark acquisition records, provenance, and manifests. Media stays local. |
| [checkpoints/](checkpoints/) and [samples/legacy/](samples/legacy/) | Existing reference weights and a legacy container |
| Repository root demo fixtures | Existing paired files and sample inputs used by launchers, scripts, and the web catalog |
| runs/ and .runtime/ | Local experiment outputs, audit receipts, build staging, and recovery copies |

Run the automated suite with an environment that also has pytest installed.

~~~powershell
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q
~~~

Source code is available under the [MIT License](LICENSE). Refer to the [benchmark acquisition guide](docs/research/protocols/PUBLIC_BENCHMARK_PROTOCOL.md) and the individual source records for media provenance.
