# Color handling checkpoint — October 2, 2026

Implemented and audited an explicit BT.709 SDR decoding contract for new reference archives. Existing compatibility archives and their recorded results remain intact. This checkpoint corrects color interpretation; it does not improve the compressed video representation.

## What changed

The earlier OpenCV-compatible decoding path uses BT.601 RGB samples for tagged BT.709 HD clips. Those samples are part of the existing fitted-model/residual contract. New sparse-profile version 3 declares limited-range 8-bit YUV420 BT.709 matrix, primaries and transfer, converting to full-range gamma-encoded BT.709 RGB. Each decoded frame must carry matching tags. Missing tags, other matrices/ranges, 10-bit video and HDR are rejected by this new contract.

Only zero-record native AV1 controls were migrated. Their compressed video, audio and empty residual payload hashes are identical to the old archives. The new color declaration adds 79–81 complete archive bytes, which are charged. Legacy correction coefficients and CNN weights are not migrated; they need new fitting under the new RGB contract. The existing sparse/CNN encoders still emit their legacy profiles.

Both the reconstruction and paired source viewer use the declared conversion. Version 3 requires the PyAV viewer backend; requesting OpenCV fails clearly. Quality auditing uses the same declared conversion for source and base. Perceptual auditing reverses BT.709 RGB to limited-range BT.709 YUV, with a separate schema and output folder.

This specifies matrix/range decoding, retaining the SDR transfer function. It is not a calibrated display/ICC pipeline, a BT.709-to-sRGB transfer conversion, or HDR tone mapping. The parameter behavior is documented in the [PyAV reformatter source](https://github.com/PyAV-Org/PyAV/blob/main/av/video/reformatter.pyx). The tested environment is recorded in the JSON report; the implementation requires PyAV 18.1.0 or later.

## Full-frame measurements

| Clip | Frames | Complete archive bytes | Source size | Native BT.709 RGB PSNR (dB) | RGB-path VMAF | Float SSIM |
|---|---:|---:|---:|---:|---:|---:|
| 01_faces_speech | 360 | 1,060,347 | 29.8775% | 41.2449 | 90.8025 | 0.995373 |
| 02_fast_action | 450 | 6,054,907 | 29.8530% | 35.6660 | 85.4731 | 0.980391 |
| 03_camera_pan | 450 | 1,243,871 | 29.6238% | 42.8173 | 92.0826 | 0.995268 |
| 04_dark_scene | 375 | 469,543 | 29.7174% | 46.3016 | 93.6294 | 0.997626 |
| 06_animation | 360 | 1,151,682 | 29.6815% | 42.3317 | 92.9976 | 0.995709 |

All 1,995 source frames and 1,995 compressed-base frames matched an independent FFmpeg explicit BT.709 limited-to-full conversion exactly: **3,990 frame checks**. Both implementations use FFmpeg-family conversion libraries; analytic black/white/color tests also check the inverse matrix independently, allowing two code values for integer rounding. No frames were sampled out. Every copied AAC track still decodes to the exact same float32 PCM bytes as its source.

Every migrated archive remains below its inherited native-experiment ceiling and below 30% of the already-compressed source. Pooled RGB PSNR uses every native 1920×1080 RGB sample. VMAF v0.6.1 and float SSIM cover each expected frame once, with matched rational frame-index timing. They include RGB conversion/clipping/rounding and must not be equated to direct base-YUV scores.

The video bitstreams did not change. Numeric changes relative to the compatibility table come from the color conversion/metric protocol; they are not rate–distortion gains. These five development clips at one budget do not prove source-equivalent video, subjective equivalence, neural superiority or novelty.

## Preserved failure cases

- `05_fine_texture.mp4`: 10-bit HLG/BT.2020 remains unsupported by the SDR experiment.
- `07_screen_recording.mp4`: copied source audio alone exceeds the complete 30% ceiling.

## Verification and evidence

Twenty-seven focused tests passed, including legacy decoding, archive integrity/layouts, invalid new/legacy color declarations, analytic color samples, exact independent FFmpeg conversion, B-frame/fractional-rate seeking, and unsupported tags/bit depth. Offscreen version-3 AAC playback, paired images, pause, seek to frame 122 and clean decoder shutdown passed. This is not a desktop listening test or complete player throughput measurement.

Saved evidence in `runs/bt709_references_2026_10_02/`:

- `config.json`, `report.json`, per-clip `report.json` and `per_frame.csv` with checksums.
- Independent source/base BGR hashes and exact conversion commands.
- `perceptual_summary.json`, complete `vmaf_frames.json` logs, RGB hashes and metric commands.
- `player_smoke.json`, plus the legacy regression playback report.

## Reproduction and viewing

```powershell
python scripts/audit_bt709_references.py
python scripts/measure_archive_perceptual.py --report runs/bt709_references_2026_10_02/report.json
python scripts/smoke_reference_player.py --file runs/bt709_references_2026_10_02/01_faces_speech/01_faces_speech_av1_bt709.neura --baseline "project dataset videos/01_faces_speech.mp4" --output runs/bt709_references_2026_10_02/player_smoke.json
python scripts/launch_vlc.py --file runs/bt709_references_2026_10_02/01_faces_speech/01_faces_speech_av1_bt709.neura --baseline "project dataset videos/01_faces_speech.mp4"
```

The migration/audit rechecks all samples and payload hashes when rerun. Changed inputs/settings require a fresh output directory. Old experiment folders are not overwritten. Space pauses, arrow keys seek, and Esc closes.

## Next research work

Run conventional and accessible strong neural baselines across several actual complete sizes. Fit any new correction in the declared BT.709 RGB domain, charge all weights/shared dependencies and compare at native geometry. Freeze a method before held-out evaluation. The original neural wrapper and fixed sparse allocation remain negative results against their charged conventional controls; this color checkpoint makes no new favorable comparison claim.
