# Public benchmarks and additional videos

Prepared October 2, 2026. Initial public excerpts are **development smoke tests**,
not sufficient evidence for a paper's generalization claims.

## Public sources

Use [Xiph's test-media collection](https://media.xiph.org/video/derf/) for
FourPeople (faces), ducks_take_off (water and motion), and park_joy (moving
people and outdoor detail). The fetch script obtains the first 120 frames of
their 8-bit 720p Y4M versions, preserves them with lossless FFV1, and independently
checks decoded planar samples against the downloaded samples. It downloads
only that prefix and records the header, frame range, hashes, original URL,
rights attribution and preservation command. No audio is added.

```powershell
python scripts/fetch_public_benchmarks.py
```

The manifest is `datasets/public_smoke_2026_10_02/manifest.json`. The individual
JSON records identify the retained lossless files. These are short excerpts
(2 seconds for FourPeople and 2.4 seconds for the 50 fps clips). Extend to
complete sequences for the final evaluation; include additional resolutions.
Xiph warns that some source timing was inferred and that rights restrictions
can vary by sequence. Retain its provenance and consult the relevant readmes.
FourPeople is listed as public domain. The SVT sequences have a linked
[source readme](https://media.xiph.org/video/derf/vqeg.its.bldrdoc.gov/HDTV/SVT_MultiFormat/SVT_MultiFormat_v10.pdf).

[UVG](https://ultravideo.fi/dataset.html) is the planned public 4K extension.
Use its source formats and licenses as supplied; do not claim HDR validation
from an 8-bit SDR experiment.

## Two distinct evaluations

1. **Codec rate–distortion:** compare reconstructions against the same raw
   sample reference at equal complete bytes per frame or bits per pixel.
   All methods receive the same frame range and timing. This evaluates coding
   efficiency and does not prove a 70% reduction against a compressed source.
2. **Cold-storage recompression:** freeze an already-compressed source recipe
   before testing. Report its encoder, version, settings, size and decoded
   quality against the raw reference. Then measure the entire `.neura` against
   that compressed source's bytes and decoded content. Also report quality
   against raw samples to expose accumulated generation loss. Do not choose
   an inflated source merely to obtain a favorable percentage.

The original neural-training encoder requires stereo Opus. A separate explicit
video-only conventional-reference path is now implemented:

```powershell
python scripts/benchmark_public_dataset.py
```

It uses a complete-archive budget of 0.05 bits per native pixel per frame,
640×360 bases, and all 120 retained frames. Achieved bit budgets and native RGB
errors are recorded in `runs/public_smoke_h264_2026_10_02/report.json`.
This is a small development test, not a full benchmark or a compression
advantage claim. No synthetic silence is introduced or reported as preserved
audio. Genuine audio equality remains a separate test with real audiovisual
sources. The reference player supports the silent archive layout with a wall
clock, and AAC-copy layouts for the newly supplied SDR sources.

## Additional clips requested from the project owner

Supply original files, preferably 10–20 seconds each, with resolution, frame
rate and recording/source details. Avoid messaging-app recompressions when
originals are available. Keep the current source files intact.

| Type | Useful challenge |
|---|---|
| Faces and speech | Skin, eyes, teeth, lips; audio synchronization |
| Fast sport/action | Motion, disocclusion and blur |
| Camera pan or handheld scene | Global motion, jitter and newly visible detail |
| Dark scene | Shadows, gradients, noise and banding |
| Grass, foliage, hair, water or rain | Fine unpredictable texture |
| Animation | Flat color, sharp edges and gradients |
| Desktop/screen recording | Small text, thin lines, scrolling and exact geometry |
| Abrupt scene cuts | Random access and reset behavior |
| 60 fps recording | Actual frame throughput and timing |
| Real stereo music/speech | Audio equality and listening checks |

Provide 1080p and 4K where possible. Keep HDR/10-bit and spatial-audio samples
in a separate future compatibility set: the current experiment rejects those
formats rather than claiming to preserve them.

## Experimental discipline

Use these initial excerpts for development. Freeze the method, rate allocation,
seed handling, color/scaling conversions and hardware budget before evaluating
additional held-out clips. Use 4 or more achieved byte points per method where
possible. Report every attempted clip, including failures; retain frame-level
data. Add perceptual and temporal metrics, actual presentation frame rates,
memory and power measurements before stronger publication claims.
