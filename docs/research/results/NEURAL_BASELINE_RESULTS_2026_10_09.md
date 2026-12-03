# Established neural baseline results — October 9 study

The study started October 9, 2026 and resumed after interruption on October 11. Complete-point hashes were verified and partial outputs preserved before recovery. Dated recovery receipts are retained with the results.

DCVC-RT from the pinned authors' implementation was run with real bitstream writing and re-decoding on all five supported native SDR clips at four QP settings. The source and supplied model hashes, adapted runtime, and coding settings are in [the frozen protocol](../protocols/DCVC_BASELINE_PROTOCOL_2026_10_09.md).

Independent audits cover **7,980 decoded frames** with pooled native BT.709 RGB PSNR and full reconstructed-RGB VMAF/float-SSIM logs. Every payload bundle copies identical decoded source AAC samples. Upstream weighted-YUV/float scores are kept separately.

## Actual rates and native quality

Payloads below exclude the two shared model files and therefore are **not standalone archival sizes**. They include actual video bits, copied AAC and ZIP metadata. Both model files total 265,663,315 bytes and are counted in the separate standalone/collection lower bounds.

| Clip | QP | Neural bitstream bytes | Payload/source, models excluded | Native RGB PSNR dB | VMAF | Float SSIM |
|---|---:|---:|---:|---:|---:|---:|
| 01_faces_speech | 0 | 94,732 | 9.8267% | 30.4869 | 46.1102 | 0.907127 |
| 01_faces_speech | 21 | 234,367 | 13.7611% | 35.3596 | 74.1696 | 0.976107 |
| 01_faces_speech | 42 | 657,696 | 25.6893% | 39.0004 | 88.3179 | 0.992885 |
| 01_faces_speech | 63 | 1,949,641 | 62.0925% | 41.7914 | 94.3679 | 0.996986 |
| 02_fast_action | 0 | 189,568 | 2.1427% | 25.6802 | 24.0025 | 0.744049 |
| 02_fast_action | 21 | 850,796 | 5.4028% | 29.2352 | 46.2189 | 0.895997 |
| 02_fast_action | 42 | 4,017,257 | 21.0146% | 34.3312 | 80.2231 | 0.973813 |
| 02_fast_action | 63 | 12,043,585 | 60.5874% | 38.8878 | 99.2011 | 0.993229 |
| 03_camera_pan | 0 | 111,864 | 8.6633% | 31.2919 | 49.7918 | 0.945615 |
| 03_camera_pan | 21 | 274,574 | 12.5384% | 36.7211 | 74.2103 | 0.979802 |
| 03_camera_pan | 42 | 698,574 | 22.6363% | 40.6698 | 88.4643 | 0.991945 |
| 03_camera_pan | 63 | 1,899,644 | 51.2408% | 43.5027 | 94.5791 | 0.996590 |
| 04_dark_scene | 0 | 25,740 | 17.2980% | 36.9223 | 70.6641 | 0.982975 |
| 04_dark_scene | 21 | 62,041 | 19.5956% | 41.4346 | 87.2860 | 0.994357 |
| 04_dark_scene | 42 | 160,572 | 25.8318% | 44.1973 | 92.9870 | 0.997206 |
| 04_dark_scene | 63 | 409,561 | 41.5900% | 45.9851 | 95.3992 | 0.998189 |
| 06_animation | 0 | 108,912 | 9.1281% | 31.1830 | 45.8836 | 0.941851 |
| 06_animation | 21 | 272,570 | 13.3459% | 36.4714 | 75.2632 | 0.981224 |
| 06_animation | 42 | 667,395 | 23.5215% | 40.5370 | 90.1672 | 0.992826 |
| 06_animation | 63 | 1,672,890 | 49.4354% | 43.2593 | 95.6565 | 0.997079 |

## Standalone and shared-model storage

The dependency-backed payload ZIP requires the author's decoder and both external models. It is not a current GUI-playable `.neura` archive. For the provided checkpoint representation, payload bytes plus 265,663,315 model bytes is a conservative standalone lower bound, before any model-member framing. This lower bound exceeds the 30% source allowance on every supplied clip/point. It does not prove that all conceivable model representations or longer archives fail.

For collection accounting, store each unique model once and one representation of each of the five source clips. Never multiply the source denominator by four merely because four QP versions were tested.

| QP used for each clip | Unique original source bytes | Shared models counted once | Collection lower-bound bytes | Lower bound/source |
|---:|---:|---:|---:|---:|
| 0 | 33,490,454 | 265,663,315 | 267,437,904 | 798.55% |
| 21 | 33,490,454 | 265,663,315 | 268,601,436 | 802.02% |
| 42 | 33,490,454 | 265,663,315 | 273,108,586 | 815.48% |
| 63 | 33,490,454 | 265,663,315 | 284,882,410 | 850.64% |

## How to interpret the comparison

The PNG/PDF figures compare actual coding payloads with native AV1/HEVC complete archives. Neural model files are explicitly excluded in those figures and accounted for above. Curves use actual achieved sizes; QP points need not match conventional targets. No BD-rate, universal codec ranking or matched-byte superiority claim is made.

The original source-byte denominator depends on acquisition encoding. These are development clips, not held-out validation. Conventional codecs retain normal prediction/GOP configurations; the neural baseline uses its native low-delay configuration. Metrics include actual uint8 reconstruction and RGB conversion/rounding. Neither VMAF nor a PSNR threshold proves perceptual transparency.

The local Python3.11/PyTorch2.5.1 CUDA fallback is an adapted runtime. Published fused-kernel speed claims must not be imported into these results; encoding overlapped other development jobs. HDR and copied-audio-infeasible cases remain recorded in the conventional sweep, not counted as neural successes.

## Reproduction and evidence

```powershell
python scripts/prepare_dcvc_inputs.py
.runtime/dcvc/Scripts/python.exe scripts/run_dcvc_baseline.py
python scripts/audit_dcvc_baseline.py
python scripts/summarize_neural_baseline.py
```

Evidence: `runs/dcvc_native_2026_10_09/` configurations/model hashes, original codec logs, actual bitstreams, decoded YUV hashes, audio hashes, per-frame RGB CSV and VMAF JSON logs. `summary/` contains CSV/JSON accounting and PNG/PDF comparison curves. Input sample identity is documented separately in the native input manifest.

A separate source-free check re-decoded all 360 recorded frames from the payload and required models with the exact same reconstructed YUV hash. The original video was not opened. This verifies source independence for that reference case; it does not make the external-model payload standalone or certify player performance. The receipt is `offline_decode_check.json`.

The next research step is to use these measured curves to choose one focused Siren-Zip mechanism, then freeze it before held-out evaluation. Reproducing an established codec is a baseline milestone, not an invention claim.
