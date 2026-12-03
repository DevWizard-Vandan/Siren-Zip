# Native rate-sweep results — October 9 study

Study started October 9, 2026 and resumed after interruption on October 11. Completed points were hash-verified; the partial AV1 attempt remains preserved. Independently computed same-protocol points retain import provenance. Encoding jobs overlapped, so elapsed times are not controlled performance comparisons.

Conventional controls at four complete storage ceilings, using native source geometry and the explicit BT.709 SDR contract. No neural improvement is claimed.

Protocol: [frozen settings](../protocols/RATE_SWEEP_PROTOCOL_2026_10_09.md). Every successful file includes exact copied AAC. Curves use actual complete archive bytes, not requested bitrate.

## Outcomes

Requested points: 56. Status counts: evaluated: 37, infeasible_copied_audio_budget: 10, failed: 1, unsupported_color_or_pixel_format: 8.
Successful reconstructed-frame comparisons: 14,835; the same frames have full RGB-path VMAF/float-SSIM logs.

## Full measurements

| Clip | Target | Codec | Actual source % | Complete bytes | RGB PSNR dB | VMAF | Float SSIM |
|---|---:|---|---:|---:|---:|---:|---:|
| 01_faces_speech | 15% | av1 | 14.9789% | 531,600 | 37.1298 | 79.8023 | 0.987091 |
| 01_faces_speech | 15% | hevc | 14.9542% | 530,723 | 33.0405 | 61.4452 | 0.963897 |
| 01_faces_speech | 20% | av1 | 19.9386% | 707,619 | 39.1478 | 86.2932 | 0.992340 |
| 01_faces_speech | 20% | hevc | 19.8679% | 705,108 | 35.2927 | 74.9589 | 0.980447 |
| 01_faces_speech | 25% | av1 | 24.9035% | 883,823 | 40.3740 | 89.2130 | 0.994346 |
| 01_faces_speech | 25% | hevc | 24.8852% | 883,171 | 36.7994 | 81.6064 | 0.987294 |
| 01_faces_speech | 30% | av1 | 29.8775% | 1,060,347 | 41.2449 | 90.8025 | 0.995373 |
| 01_faces_speech | 30% | hevc | 29.7546% | 1,055,985 | 37.8131 | 85.2752 | 0.990296 |
| 02_fast_action | 15% | av1 | 14.9546% | 3,033,161 | 32.1223 | 65.5206 | 0.952229 |
| 02_fast_action | 15% | hevc | 14.9595% | 3,034,158 | 30.5905 | 56.7230 | 0.929591 |
| 02_fast_action | 20% | av1 | 19.9119% | 4,038,608 | 33.5312 | 74.0822 | 0.966188 |
| 02_fast_action | 20% | hevc | 19.9527% | 4,046,882 | 31.9557 | 66.9846 | 0.951773 |
| 02_fast_action | 25% | av1 | 24.9498% | 5,060,423 | 34.6797 | 80.4553 | 0.974742 |
| 02_fast_action | 25% | hevc | 24.9332% | 5,057,051 | 33.1036 | 75.0259 | 0.964949 |
| 02_fast_action | 30% | av1 | 29.8530% | 6,054,907 | 35.6660 | 85.4731 | 0.980391 |
| 02_fast_action | 30% | hevc | 29.9187% | 6,068,235 | 34.1473 | 81.6104 | 0.973864 |
| 03_camera_pan | 15% | av1 | 14.9415% | 627,376 | 38.1422 | 81.9755 | 0.986499 |
| 03_camera_pan | 15% | hevc | 14.9320% | 626,978 | 34.5240 | 67.5801 | 0.974329 |
| 03_camera_pan | 20% | av1 | 19.8415% | 833,123 | 40.3877 | 87.3913 | 0.991850 |
| 03_camera_pan | 20% | hevc | 19.8192% | 832,187 | 37.4395 | 80.4352 | 0.985670 |
| 03_camera_pan | 25% | av1 | 24.7906% | 1,040,929 | 41.8460 | 90.2959 | 0.994076 |
| 03_camera_pan | 25% | hevc | 24.8207% | 1,042,194 | 39.2452 | 86.3057 | 0.990565 |
| 03_camera_pan | 30% | av1 | 29.6238% | 1,243,871 | 42.8173 | 92.0826 | 0.995268 |
| 03_camera_pan | 30% | hevc | 29.7400% | 1,248,750 | 40.4683 | 89.2773 | 0.992837 |
| 04_dark_scene | 20% | av1 | 19.8636% | 313,851 | 41.2138 | 83.8523 | 0.993368 |
| 04_dark_scene | 25% | av1 | 24.8595% | 392,787 | 44.8312 | 91.7466 | 0.996861 |
| 04_dark_scene | 25% | hevc | 24.7183% | 390,556 | 37.5765 | 74.5875 | 0.988389 |
| 04_dark_scene | 30% | av1 | 29.7174% | 469,543 | 46.3016 | 93.6294 | 0.997626 |
| 04_dark_scene | 30% | hevc | 29.8233% | 471,216 | 40.1207 | 84.6423 | 0.993416 |
| 06_animation | 15% | av1 | 14.9567% | 580,339 | 37.6911 | 81.2153 | 0.987035 |
| 06_animation | 15% | hevc | 14.9181% | 578,842 | 33.3159 | 62.0366 | 0.964667 |
| 06_animation | 20% | av1 | 19.9478% | 774,001 | 39.9178 | 87.9249 | 0.992280 |
| 06_animation | 20% | hevc | 19.8748% | 771,167 | 35.9646 | 77.2793 | 0.981867 |
| 06_animation | 25% | av1 | 24.9138% | 966,687 | 41.3772 | 91.2496 | 0.994538 |
| 06_animation | 25% | hevc | 24.9312% | 967,364 | 37.6400 | 84.3142 | 0.988332 |
| 06_animation | 30% | av1 | 29.6815% | 1,151,682 | 42.3317 | 92.9976 | 0.995709 |
| 06_animation | 30% | hevc | 29.9680% | 1,162,798 | 38.8359 | 88.0359 | 0.991492 |

## Preserved failures

- 04_dark_scene: **failed** — Frozen two-pass native codec fitting failed at this ceiling; full error and encoder attempts remain in the report/result folder
- 04_dark_scene: **infeasible_copied_audio_budget** — Copied AAC representation alone consumes the entire archive allowance
- 05_fine_texture: **unsupported_color_or_pixel_format** — Keep source intact; experiment requires tagged limited-range 8-bit SDR BT.709
- 07_screen_recording: **infeasible_copied_audio_budget** — Copied AAC representation alone consumes the entire archive allowance

## Interpretation

These are same-ceiling controls with measured size differences, not exact matched-byte pairs. Consult actual sizes before interpreting small quality differences. RGB conversions include clipping/rounding; compare within this BT.709 protocol. VMAF/SSIM do not establish subjective transparency.

The compressed-source acquisition recipe affects source-relative savings. The five supported clips are development inputs, not independent held-out validation. A neural baseline and a newly specified candidate must be compared under the same accounting before a neural advantage can be claimed. No BD-rate or playback-speed claim is made here.

## Evidence and reproduction

```powershell
python scripts/benchmark_rate_sweep.py
python scripts/summarize_rate_sweep.py
```

Evidence is in `runs/rate_sweep_2026_10_09/`: frozen config, per-point fits/commands/attempts, playable archives, complete RGB frame audits, metric logs and audio hashes. `summary/` contains CSV/JSON tables and PNG/PDF PSNR/VMAF curves.

## Separate exploratory HEVC diagnostic

The frozen dark-scene 20% HEVC two-pass fit failed. A later constant-QP51 diagnostic fits in 313,669/316,005 complete bytes with identical decoded AAC, but measures only 32.7057 dB and 46.7991 VMAF. It is not inserted into the frozen curves or counted as a successful two-pass point. This distinguishes the fitting-path failure from a universal storage impossibility. CRF51 exceeded the ceiling; QP54 was rejected by the build; QP51 completed. Full diagnostic evidence is saved in `runs/diagnostic_hevc_dark20_2026_10_11/`.
