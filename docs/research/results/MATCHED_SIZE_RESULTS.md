# Matched-size experiment — October 2, 2026

## Research question and answer

Does the current hybrid archive outperform conventional encoding when the
conventional encoder receives the same **complete archive byte ceiling**?

**On this clip and these encoder settings, no.** H.264, HEVC and AV1 controls
all score higher in global native RGB PSNR. The original hybrid's improvement
over its unchanged base does not establish a compression advantage: giving
the base encoder the model's storage allocation produces a better result.

This is a useful negative result and a direction for redesign. It is not a
general impossibility result for neural compression or a statement about every
encoder, resolution, clip or perceptual metric.

## Protocol

- Source: `13 secs test video.mkv`, 8,170,505 bytes, 3840×2160 AV1,
  332 frames at 24000/1001 fps. SHA-256:
  `1425ca32c8f931ae140537f9880280146ec0fac7c169642a9c6d43d44b8b4999`.
- Ceiling: the original hybrid's actual 2,272,045 bytes, or 27.8079% of source.
- All controls receive the identical 215,410-byte Ogg Opus payload. Its decoded
  float32 samples match the source. Audio is not transcoded or omitted.
- Each conventional control is self-contained: ZIP framing, one MP4 video,
  the same audio payload and a manifest containing source identity, geometry,
  codec and member hashes. ZIP stores media without further compression.
- Controls have no neural model or gate; their available video budget therefore
  includes the bytes those components consumed in the hybrid. Their separate
  control manifest is simpler than the hybrid manifest. Actual overhead and
  achieved complete sizes, rather than an assumed overhead, determine the fit.
- Two-pass rate control is corrected using achieved archive sizes. Every final
  control is under the ceiling and within 0.25% of it. No padding fills unused
  bytes. Failed/oversized attempts and encoder commands remain in the report.
- H.264: libx264, slow preset. HEVC: libx265, slow preset. AV1: libaom-av1,
  cpu-used 4, row-mt enabled. These configurations are recorded controls, not
  a search for globally optimal codec settings.
- All video is encoded at 960×540. Decoded RGB frames are compared against
  decoded source frames resized with area filtering for working-resolution
  metrics. For native comparison each reconstruction is enlarged to
  3840×2160 with identical OpenCV bilinear filtering. Every frame is checked.
- Measurements use direct decoder output, never a lossy viewing-copy export.
  PSNR is global RGB squared error, with 8-bit full-scale 255; it is not luma
  PSNR, VMAF, HDR quality, or proof of perceptual indistinguishability.

## Results

| Self-contained representation | Total bytes | Source size | Global RGB PSNR at 540p | Global RGB PSNR at native 4K |
| --- | ---: | ---: | ---: | ---: |
| Original hybrid, working-resolution gate | 2,272,045 | 27.8079% | 41.6084 dB | 40.6356 dB |
| H.264 control | 2,267,578 | 27.7532% | 41.6432 dB | 40.8251 dB |
| HEVC control | 2,270,652 | 27.7908% | 42.6674 dB | 41.6247 dB |
| AV1 control | 2,267,454 | 27.7517% | 43.6159 dB | 42.2906 dB |
| Hybrid with native-resolution gate, additional ablation | 2,272,041 | 27.8078% | 41.5725 dB | 40.6741 dB |

H.264 gains 0.1895 dB, HEVC 0.9891 dB and AV1 1.6550 dB over the original
hybrid in native RGB PSNR, despite all three using slightly fewer bytes.
These are distortion differences at one rate point, not BD-rate savings.
No claims about perceptual preference follow from this table alone.

The unchanged hybrid base, with enhancement bypassed as an ablation, scores
40.5748 dB at native size. Always applying the model scores 40.6155 dB.
These ablations use the original video payload; they are not the matched-size
base-only control, which was separately encoded using the reclaimed model bits.

## Gate criterion problem and correction

The original gate was selected using 540p RGB error. Of 332 frames, it enhances
292. In **163** frames that decision improves working-resolution error but
increases native-resolution error after enlargement. Aggregating error hides
these per-frame regressions.

`scripts/retarget_hybrid_gate.py` selects between the identical decoded base and
its identical neural correction using recorded native RGB squared errors.
It validates the input archive and per-frame CSV hashes, preserves video,
audio and model bytes, and changes only the frame-decision bits and resulting
integrity metadata. The new gate enhances 129 frames and changes 163 decisions.

New artifact: `shangchi_13s_hybrid_native_gate.neura`, 2,272,041 bytes.
All 332 frames were independently decoded again against the source, and copied
audio identity was checked. Measured native PSNR exactly matches the prediction:
40.6741 dB, versus 40.6356 dB before. Working-resolution PSNR falls slightly to
41.5725 dB. This is a small native-pixel-error improvement, not a demonstrated
perceptual benefit. The correction remains behind the matched H.264 control.
Native-error selection is an encoder-side ablation, not a novelty claim.

To view the additional artifact beside the source:

```powershell
python scripts/launch_vlc.py --file "shangchi_13s_hybrid_native_gate.neura" --baseline "13 secs test video.mkv"
```

The original working artifact is preserved. The native-gate variant's decoding
latency has not been benchmarked; fewer enabled frames alone does not establish
sustained 60-FPS playback or CPU feasibility.

## Reproducible artifacts

`runs/matched_size_2026_10_02/` contains:

- `config.json`: input hashes and fitting configuration.
- `report.json`: all-frame summary, encoder commands, attempts and audio check.
- `per_frame.csv`: per-frame working/native error and PSNR for each method.
- `comparison.png` and `comparison.pdf`: a single-size-point comparison figure.
- `h264/`, `hevc/`, `av1/`: selected `control.zip`, evaluated `video.mp4`, fitting
  records and retained attempt logs. These ZIP controls are evaluation artifacts,
  not a supported `.neura` player profile. Video-only MP4s omit the separate audio.

`runs/hybrid_native_gate_report.json` contains the independent audit of the
new gate; the [gate report](../evidence/shangchi_13s_hybrid_native_gate.gate.json) records its decisions,
predicted quality, exact artifact hashes and scope.

Reproduce into a **fresh directory**, because existing outputs are protected:

```powershell
python scripts/benchmark_matched_size.py --output-dir "runs/matched_size_repeat"
```

Resume completed fitting work with identical inputs/settings:

```powershell
python scripts/benchmark_matched_size.py --output-dir "runs/matched_size_repeat" --resume
```

To generate a distinct native-gate artifact from that experiment:

```powershell
python scripts/retarget_hybrid_gate.py --experiment "runs/matched_size_repeat" --output "hybrid_native_gate_repeat.neura"
python scripts/verify_hybrid_mvp.py "hybrid_native_gate_repeat.neura" --source "13 secs test video.mkv" --report "runs/native_gate_repeat.json" --benchmark-frames 0
```

Resume verifies input and saved output hashes. If interruption occurred inside
an unfinished encoding attempt, the script refuses to overwrite it; use a
fresh directory. Inputs and original archive are never overwritten.

## Consequences for the next phase

1. Keep source-resolution distortion in the encoder decision criterion.
2. Run 1080p/native-size controls and multiple rates to determine how much
   quality is lost to working resolution versus video coding itself.
3. Evaluate smaller/sparse enhancement and selective residuals only with a
   strong matched-size base. A useful component must beat spending its bytes
   on the base and must justify its additional decode cost.
4. Expand to independent content classes and report perceptual/temporal metrics.
5. State the present result accurately in the eventual paper: a working hybrid
   archive and a measured negative comparison, not demonstrated codec superiority.

The course prototype remains functional. A publishable or patentable improvement
still requires a specific mechanism and evidence beyond this experiment.
