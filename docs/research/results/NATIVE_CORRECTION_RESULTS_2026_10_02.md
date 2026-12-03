# Native correction results — October 2, 2026

Full-frame experiment on all five supported SDR clips. The same complete byte ceiling is used for native AV1 and the charged correction candidate; achieved bytes differ and are reported. Both preserve exact decoded AAC samples.

The fixed design is in [the protocol](../protocols/NATIVE_CORRECTION_PROTOCOL.md). DCT residual coding and error-based selection are established techniques; this experiment does not establish neural or patent novelty.

## Native quality and actual complete bytes

| Clip | 540p AV1 native PSNR | Native AV1 bytes | Native AV1 PSNR | Corrected bytes | Corrected PSNR | Delta vs native AV1 |
|---|---:|---:|---:|---:|---:|---:|
| 01_faces_speech | 36.955 | 1,060,266 | 41.316 | 1,063,671 | 41.221 | -0.095 |
| 02_fast_action | 33.765 | 6,054,828 | 35.684 | 6,068,490 | 35.574 | -0.111 |
| 03_camera_pan | 37.384 | 1,243,792 | 42.899 | 1,255,093 | 42.834 | -0.065 |
| 04_dark_scene | 42.138 | 469,462 | 46.423 | 471,657 | 46.356 | -0.067 |
| 06_animation | 38.828 | 1,151,601 | 42.427 | 1,158,437 | 42.367 | -0.060 |

PSNR is global RGB PSNR at 1920×1080, over every source frame. The legacy OpenCV RGB matrix is explicitly documented in the protocol. This is not a source-equivalent-quality or exact matched-rate claim.

## Actual reconstruction perceptual metrics

| Clip | Native AV1 VMAF | Corrected VMAF | VMAF delta | Native AV1 float SSIM | Corrected float SSIM |
|---|---:|---:|---:|---:|---:|
| 01_faces_speech | 90.262 | 90.092 | -0.170 | 0.995217 | 0.995119 |
| 02_fast_action | 85.471 | 84.891 | -0.580 | 0.980411 | 0.979845 |
| 03_camera_pan | 92.053 | 91.910 | -0.143 | 0.995303 | 0.995198 |
| 04_dark_scene | 93.723 | 93.572 | -0.150 | 0.997621 | 0.997600 |
| 06_animation | 92.944 | 92.804 | -0.141 | 0.995842 | 0.995750 |

These metrics include actual stored corrections, not just the base MP4. Both candidates share the compatibility-RGB inverse-matrix path. Compare within this protocol, not directly with the earlier base-YUV VMAF table. The first face-only schema-1 metric trial remains in `av1_native/perceptual/`; it used a different inverse matrix and is superseded by `perceptual_compatibility_rgb/`.

## Decision

The corrected configuration scores higher than full-budget native AV1 on 0/5 clips in global RGB PSNR and 0/5 in mean VMAF. Its gains over its own reduced-budget base are ablations, not proof of improved compression.

Do not promote this fixed 3% spatial correction allocation as the main research contribution without repeatable quality gains that justify both actual bytes and decoding cost. Small positive differences, if any, require closer byte matching and additional rate points. These five clips are development tests, not independent held-out validation.

## CPU timing after encoding/metric jobs

| Clip | Native AV1 mean / p95 ms | Corrected mean / p95 ms | Corrected frames >16.67 ms |
|---|---:|---:|---:|
| 01_faces_speech | 15.57 / 51.41 | 16.29 / 51.29 | 32.1% |
| 02_fast_action | 29.64 / 120.70 | 31.07 / 119.20 | 54.4% |
| 03_camera_pan | 15.87 / 59.12 | 16.50 / 58.34 | 29.0% |
| 04_dark_scene | 17.91 / 54.01 | 18.50 / 53.19 | 47.6% |
| 06_animation | 13.71 / 43.21 | 14.21 / 45.26 | 25.1% |

Timings use separate sequential OpenCV passes after encoding and metric jobs complete, with five warmup frames excluded. They cover CPU decode/RGB/correction and exclude loading, hashing, GUI, audio and display. OpenCV operations use four requested threads; codec threading is automatic. Desktop load and thermal state are not controlled. These are not four-core, mobile, hardware-decoder or end-to-end 60-fps measurements.

## Preserved failure cases

The original seven-clip inventory is retained: the 10-bit HLG fine-texture input remains unsupported by this SDR pipeline; the screen clip's exact copied AAC representation still exceeds its 30% whole-file allowance before video is stored. Neither is silently converted or removed to claim universal success.

## Evidence and reproduction

```powershell
python scripts/benchmark_native_corrections.py
python scripts/measure_archive_perceptual.py
python scripts/measure_native_decode.py
python scripts/summarize_native_corrections.py
```

View the stronger native faces reference beside its source:

```powershell
python scripts/launch_vlc.py --file "runs/native_corrections_2026_10_02/01_faces_speech/av1_native/01_faces_speech_av1_native.neura" --baseline "project dataset videos/01_faces_speech.mp4"
```

This is a conventional reference with zero correction records, using the updated viewer decoder.

Evidence: `runs/native_corrections_2026_10_02/report.json`, `perceptual_summary.json`, `quiet_decode.json`, per-clip archive/frame audit hashes, full VMAF logs, encoder attempts/commands, and software/hardware snapshots. Exportable tables and PNG/PDF figures are in its `summary/` folder.

The experimental viewer defaults to the tested PyAV software path; research timings above remain OpenCV. Viewer seek checks for legacy neural, Opus, AAC and silent inputs are saved separately. A decoder-backend comparison has its own frame hashes and scope, and must not be confused with compression novelty.

The [updated prior-art map](../PRIOR_ART_UPDATE_2026_10_02.md) includes LCEVC, neural wrappers and recent scalable INR work. Further implementation should target a specific mechanism with a measurable advantage, rather than a new extension or generic progressive decoding.

## Tested viewer decoder improvement

A separate complete 360-frame test on the corrected native faces archive compares the earlier OpenCV viewer path with PyAV/libdav1d. The reconstructed RGB hashes match exactly. The first five frames and hashing are excluded from timing.

| Software path | Requested codec threads | Mean ms | p95 ms | Average throughput |
|---|---:|---:|---:|---:|
| opencv / OpenCV default | automatic | 16.31 | 52.07 | 61.3 fps |
| pyav / libdav1d | 4 | 6.42 | 8.12 | 155.8 fps |

This is an improvement to software decoding on this named laptop configuration, with different decoder builds/thread settings. It does not change archive size or compression quality, and is not a new codec or a 60-fps player certification. Full GUI, paired-source decoding, audio and presentation are excluded. The profiles retain the explicitly documented compatibility RGB matrix; true color-managed rendering remains future work.
