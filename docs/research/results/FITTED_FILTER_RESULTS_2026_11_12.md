# Fitted RGB filter results — 12 November 2026

The frozen 64-byte, clip-fitted 3x3 RGB filter **failed the development screen**
on the five supported SDR clips. Retire this configuration as a candidate
improvement. Keep its results as a measured component comparison.

## Measured outcome

Every candidate retained the exact AV1 and AAC payloads of its existing 20%
reference. Coefficients, frame decisions and additional ZIP/manifest framing
cost 433–449 bytes per complete archive. All five remained below their source
size ceilings, at 19.85–19.96% of the compressed originals.

| Clip | AV1 bytes | Filtered bytes | Native RGB PSNR gain, dB | VMAF change | Added p95 decoding, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Faces/speech | 707,619 | 708,054 | +0.00196 | −0.05613 | 83.82 |
| Fast action | 4,038,608 | 4,039,056 | +0.01091 | +0.01075 | 104.93 |
| Camera pan | 833,123 | 833,572 | +0.00413 | −0.10265 | 91.27 |
| Dark scene | 313,851 | 314,284 | +0.02217 | −0.62476 | 135.50 |
| Animation | 774,001 | 774,434 | +0.00396 | −0.13743 | 126.44 |

The mean of the five per-clip PSNR gains is 0.00863 dB. The mean VMAF change
is −0.18204. These are arithmetic means of per-clip changes. Each clip's PSNR
uses pooled squared RGB error across every native frame.

The frame gate selects filtering only when its quantized output reduces RGB
squared error. It selected 198/360, 343/450, 262/450, 284/375 and 180/360 frames,
respectively. Always-on filtering lowered pooled PSNR for faces, camera pans
and animation. The stored gate removed those RGB regressions while perceptual
scores still decreased on four clips.

| Frozen promotion requirement | Outcome |
| --- | --- |
| All five archives fit the original ceiling | Passed |
| At least three clips gain 0.10 dB | Failed, zero clips reached 0.10 dB |
| Mean VMAF change is nonnegative | Failed, −0.18204 |
| Each VMAF change is at least −0.20 | Failed on the dark scene |
| Added p95 decode time is at most 8 ms per clip | Failed on all five |

## Verification and scope

Independent audits compared all 1,995 candidate reconstructions and all 1,995
baseline frames at native 1920×1080. Every copied AAC track has identical
decoded float32 samples. All 1,995 source-free candidate reconstructions match
the RGB hashes recorded during perceptual measurement. Baseline RGB, per-frame
error CSVs and per-frame VMAF/SSIM values exactly reproduce the October study.
All stored candidate and metric evidence hashes were checked again after the run.

Thirty-nine relevant tests passed. An offscreen test of the stored faces
archive passed paired playback, pause, seek to frame 126, exact paired image
comparison, audio initialization and worker shutdown.

Timing uses the Intel Core i7-13650HX software CPU path, with four OpenCV,
PyAV and BLAS threads requested. Within each candidate audit, a base-only pass
precedes a pass with the stored gate and filter. The added p95 column is the
difference of these two distributions' p95 values. Hashing and perceptual
measurement ran outside those timed passes. GUI, audio, display, loading and
the first five frames are excluded. Sequential pass order and single-run
timings limit precision. This implementation uses float64 accumulation to
make its integer coefficient arithmetic exact.

This was a same-base development screen. The filtered archives spend more
bytes than their AV1 references, from the references' unused allowance. The
screen failed before promotion to newly fitted matched-byte controls,
multiple-rate validation or unused clips. Its result applies to this frozen
filter and implementation on these five development clips. The source-quality
cold-storage target and a Siren-Zip compression advantage remain open.

Adaptive filtering has established prior art. The protocol records AV1's
restoration filters as a close component. The result supplies a decision about
this prototype's correction cost. [Frozen protocol](../protocols/FITTED_FILTER_PROTOCOL_2026_11_12.md)

## Reproduction and evidence

```powershell
python scripts/experiment_fitted_filter.py
python -m pytest tests/test_rate_sweep.py tests/test_matched_size_budget.py tests/test_media_capture.py tests/test_sparse_residual.py tests/test_hybrid_mvp.py tests/test_native_gate.py tests/test_dcvc_resume.py tests/test_fitted_filter.py -q
python scripts/smoke_reference_player.py --file runs/fitted_filter_2026_11_12/01_faces_speech/01_faces_speech_fitted_filter.neura --baseline "project dataset videos/01_faces_speech.mp4" --output runs/fitted_filter_2026_11_12/player_smoke.json
```

The complete report is `runs/fitted_filter_2026_11_12/report.json`. Per-clip
folders retain both full-frame CSV audits, both reconstructed-RGB metric logs,
coefficients, selection counts, timing summaries, audio hashes and source-free
RGB hashes. `summary.csv` is derived from that report. `environment.json`
records local package versions and hardware. `player_smoke.json` records the
offscreen check. Stored `.neura` files remain under the existing media ignore rule.

The first baseline recheck stopped because the guard compared libvmaf's
wall-clock throughput field along with quality. The interrupted directory and
original protocol were preserved. The corrected guard verifies the old log
hash, exact RGB hash and all JSON fields except processing throughput. A
regression test confirms that changed quality still fails. The final run used
the original filter, fitting, gating, input and promotion settings.
