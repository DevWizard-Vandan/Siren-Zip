# Seven supplied clips: first complete evaluation

October 2, 2026. This checkpoint establishes repeatable conventional controls
and exposes format/budget failures. It does not claim a neural compression
advantage, source-equivalent video or a publishable/patentable invention.

## Source inventory and provenance

All seven local MP4 files were hashed and inspected with full-frame FFprobe
counts. They are 1920×1080 with one 48 kHz stereo AAC track. Six use 8-bit SDR
BT.709; `05_fine_texture.mp4` uses 10-bit HLG / BT.2020 with mastering-display
metadata and 60 fps. The HDR source remains intact and is excluded from the
8-bit SDR quality pipeline.

The owner supplied YouTube URLs, 15-second cut ranges, and acquisition options
including `--force-keyframes-at-cuts`. The frozen local files are the
recompression references. Selected YouTube format IDs and complete cutting
encoder commands/versions were not supplied; exact acquisition cannot yet be
reproduced from URLs alone. Do not describe these files as pristine camera
masters or raw-reference benchmarks. Source URLs do not establish redistribution
permission. Provenance and local hashes are retained without redistributing the
source clips as a public research dataset.

Content inspection found that the faces clip also includes equipment shots and
graphics; the camera-pan clip is a multishot montage; and the screen clip shows
a video-editor interface rather than Excel. Recorded category notes reflect
the observed content, not only filenames. A continuous-pan example and an
8-bit SDR fine-texture example would improve coverage. The HDR texture example
is useful for a separate future compatibility test.

## AAC support and audio results

The experimental sparse/reference format now supports copied AAC in M4A and
an explicit silent layout, in addition to the existing Opus layout. Audio is
remuxed without lossy re-encoding. All **seven** copied AAC files decode to the
same float32 PCM samples as their source tracks. Each produces 5,767,168 PCM
bytes; individual hashes are in `audio_passthrough.json`. This preserves the
already-compressed source audio, not a hypothetical pristine recording.

AAC and silent playback were checked offscreen with paired images, advancing
audio clock for AAC, no media error and clean decoder shutdown. The player
also now holds the final video-frame interval and waits for natural audio end,
rather than pausing audio at the start of the last frame. Opus, AAC and silent
end-of-playback checks passed. Offscreen checks are not listening tests or
proof of real-time presentation on another device.

See [profile contracts and implementation limits](../../architecture/EXPERIMENTAL_PROFILES.md).
The original CNN-training encoder still supports the older Opus profile; AAC
support here covers the conventional/sparse reference path, not new CNN fits.

## Experimental protocol

For each eligible source, fit a 960×540 H.264 or AV1 base under a **30% complete
archive ceiling**, including copied AAC, manifest, ZIP framing and a zero-record
correction payload. These `.neura` files are explicitly conventional references.
Reserve 400 bytes for the playable wrapper when fitting the control container.
Allow at most 1% underspending in rate fitting; actual bytes are reported.

H.264 uses libx264 `slow`; AV1 uses libaom `cpu-used=4`, row multithreading.
Both use two-pass encoding with four encoder threads, 8-bit YUV420 output and
source frame timing. Frame PTS are checked for supported constant-rate timing.
Every decoded source/reconstruction frame is compared at native 1920×1080.
OpenCV RGB PSNR uses bilinear enlargement and pooled squared error. No frames
are sampled out of quality evaluation.

Full-frame VMAF and the libvmaf `float_ssim` feature use FFmpeg YUV420 conversion
and bilinear enlargement. Both inputs get the same rational frame-index timebase
and `setpts=N`; repeated final frames are disabled. All expected frame numbers
must appear exactly once. VMAF uses the HD `vmaf_v0.6.1` model, four metric
threads, no subsampling. FFmpeg is 8.0.1; the libvmaf log's version identifier is
`e0d9b82d`. Commands and frame logs are saved. The
[official VMAF/FFmpeg documentation](https://github.com/Netflix/vmaf/blob/master/resource/doc/ffmpeg.md)
explains the need for matched frame timing and appropriate evaluation geometry.

The FFmpeg/YUV and OpenCV/RGB paths have distinct color/scaling implementations.
Their metrics complement each other; do not equate float SSIM with MS-SSIM or
interpret VMAF as proof of perceptual identity.

## Full-frame results

Five eligible sources contain 1,995 frames in total. Both codecs were audited,
giving **3,990 reconstructed-frame comparisons**, plus full-frame metric logs.

| Source | Frames | H.264 native PSNR | AV1 native PSNR | H.264 mean VMAF | AV1 mean VMAF |
|---|---:|---:|---:|---:|---:|
| Faces / mixed interview footage | 360 | 36.1095 | 36.9555 | 70.0990 | 74.2148 |
| Fast drone action / inset | 450 | 33.1232 | 33.7652 | 66.0319 | 70.2244 |
| Mixed scenes / cuts | 450 | 36.2933 | 37.3838 | 71.8824 | 77.7929 |
| Dark scene | 375 | 39.7042 | 42.1376 | 66.0794 | 72.6622 |
| Animation | 360 | 37.6464 | 38.8283 | 71.9965 | 76.4830 |

PSNR values are dB. VMAF values are model predictions, not human ratings.

| Source | H.264 entire bytes | H.264/source | AV1 entire bytes | AV1/source |
|---|---:|---:|---:|---:|
| Faces | 1,063,517 | 29.9668% | 1,063,679 | 29.9714% |
| Fast action | 6,051,463 | 29.8360% | 6,068,499 | 29.9200% |
| Mixed scenes | 1,257,294 | 29.9435% | 1,255,093 | 29.8911% |
| Dark scene | 473,460 | 29.9653% | 471,662 | 29.8515% |
| Animation | 1,163,109 | 29.9760% | 1,158,449 | 29.8559% |

Achieved codec-pair sizes differ by up to about 0.4%; this is a same-ceiling
initial comparison, not a claim of identical byte counts. AV1 scores higher in
native RGB PSNR and mean VMAF on all five. Additional rate points and closer
byte matching are needed for rate–distortion claims.

Mean libvmaf float SSIM ranges from 0.9771–0.9959 for H.264 and
0.9812–0.9981 for AV1. High SSIM coexists with substantially lower VMAF: do
not choose the most favorable metric to declare source-equivalent quality.
The 540p representation and current evidence do **not** satisfy the original
native-quality archival objective. Nor does a conventional base inside a new
extension constitute a new codec or patentable mechanism.

## Failures are part of the result

| Input | Outcome | Evidence |
|---|---|---|
| `05_fine_texture.mp4` | Unsupported by current SDR experiment | 10-bit HLG / BT.2020 at 60 fps; no silent tone mapping |
| `07_screen_recording.mp4` | Copied-audio budget infeasible | Entire source 709,454 bytes; 30% ceiling 212,836 bytes; copied AAC/M4A alone 269,040 bytes |

The screen clip's copied audio takes about **37.92%** of source bytes before
storing any video. Generic lossless packing reduces that M4A to 257,584 bytes
with Zstandard level 19 or 259,680 with xz level 9, still above the complete
target. This is a demonstrated limitation of these representations, not a proof
that every conceivable lossless audio representation is impossible. Losing
audio, adding synthetic silence or changing the source-size denominator would
not be a valid way to report success.

## Public raw-reference smoke tests

Three verified 720p Xiph excerpts were also encoded as silent conventional
references with 640×360 bases. Each uses the first 120 frames and a 691,200-byte
whole-archive ceiling (0.05 bits per native pixel per frame). Native RGB PSNR is
31.275 dB for FourPeople, 23.496 dB for ducks_take_off and 21.895 dB for park_joy.
These short raw-reference tests expose substantial detail loss. They do not
use raw/FFV1 sizes to claim 70% savings against compressed sources. See the
[public-source protocol](../protocols/PUBLIC_BENCHMARK_PROTOCOL.md) for provenance and scope.

## Reproduction and viewing

From the project root, completed runs verify cached payloads and reports:

```powershell
python scripts/benchmark_project_dataset.py
python scripts/benchmark_project_dataset.py --codecs av1 --output-dir runs/project_dataset_av1_540_2026_10_02
python scripts/measure_dataset_perceptual.py
python scripts/measure_dataset_perceptual.py --report runs/project_dataset_av1_540_2026_10_02/report.json
python scripts/summarize_project_dataset.py
python scripts/benchmark_public_dataset.py
```

Use new inventory/output paths for fresh settings; existing configurations are
frozen and mismatched resumes are rejected. `inventory_project_dataset.py`
creates a fresh source inventory and refuses to overwrite the current one.

AV1 face reference, side by side:

```powershell
python scripts/launch_vlc.py --file "runs/project_dataset_av1_540_2026_10_02/01_faces_speech/av1/01_faces_speech_av1.neura" --baseline "project dataset videos/01_faces_speech.mp4"
```

Space pauses, arrow keys seek and Esc closes. These files are conventional
references with copied AAC, not the original learned hybrid.

Evidence and exportable plots:

- `runs/project_dataset_2026_10_02/inventory.json`, `provenance.json`,
  `audio_passthrough.json`, `audio_lossless_packing.json` and source contact sheet.
- `runs/project_dataset_h264_540_2026_10_02/report.json`.
- `runs/project_dataset_av1_540_2026_10_02/report.json`.
- Per-source per-frame RGB CSV, VMAF/SSIM JSON, commands and checksums.
- `runs/project_dataset_summary_2026_10_02/results.csv`, `results.json`,
  `comparison.png` and `comparison.pdf`.
- `runs/project_dataset_2026_10_02/player_audio_layout_smoke.json` and
  `player_end_smoke.json`.

## Remaining work before the paper

Compare an actual proposed correction/allocation method against these strong
controls with all its bytes charged. Test at several sizes and resolutions;
freeze the method before further held-out sequences. Add temporal quality,
text/region fidelity, viewing tests, actual playback frame rate, memory/power
measurements and longer-archive behavior. Keep HDR and 60-fps compatibility
requirements distinct from passing an SDR size test. Establish a concrete
technical contribution and search its closest prior art before drafting patent
claims or describing the result as publication-ready.
