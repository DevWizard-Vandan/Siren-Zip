# Hybrid .neura MVP

First implementation trained September 25, 2026; audited October 1, 2026.

This MVP establishes a self-contained **base video + learned correction + copied
audio** path. It is a functional research starting point. It does not establish
source-equivalent 4K quality, a new state-of-the-art codec, or patentable novelty.

## Try the saved artifact

From the project directory in a standalone PowerShell/Windows Terminal:

```powershell
python scripts/launch_vlc.py --file "shangchi_13s_hybrid_mvp.neura"
```

This automatically selects the new experimental viewer rather than the older
NEU2 player. Space pauses/resumes, the arrow keys seek five seconds, and Escape
closes. A CUDA-enabled PyTorch installation uses the GPU when available. On a
CPU, the learned correction is currently too slow for real-time playback. Try
the explicitly different base-only mode for faster viewing:

```powershell
python scripts/launch_vlc.py --file "shangchi_13s_hybrid_mvp.neura" --base-only
```

To compare videos side by side:

```powershell
python scripts/launch_vlc.py --file "shangchi_13s_hybrid_mvp.neura" --baseline "13 secs test video.mkv"
```

The source is on the left and reconstruction on the right. Both panels show
the same frame index, share pause/seek controls, and use one audio track to
avoid doubled sound. The original source is verified against the archived
source hash. Source frames retain native resolution until display scaling;
both panels fit their window size. Decoding the additional 4K source increases
playback cost, so use Space to pause for a still-frame quality comparison.

The base-only mode omits the neural improvement. The viewer uses an audio clock,
a background decoder and a three-frame queue. If decoding falls behind audio,
it skips overdue video frames. This preserves responsiveness but does not
guarantee that every source frame is displayed or that audio/video drift is zero.
Desktop visibility must still be checked in the user's interactive session;
the automated GUI check ran with Qt's offscreen platform.

A conventional viewing copy is available locally as
`runs/hybrid_mvp_view.mkv`. It was re-encoded from the reconstructed frames and
is **not** the archive or the exact decoder output. Its 4,503,425-byte size does
not count as the `.neura` storage size. The lossless PNG preview is
`runs/hybrid_mvp_preview.png`: three sample rows, downsampled source on the left
and direct hybrid reconstruction on the right.

## Measured result

Reference: `13 secs test video.mkv`, 3840×2160 AV1, 332 frames at 24000/1001 FPS,
stereo 48 kHz Opus. The model was trained on this same clip; this is not a
held-out test of a general-purpose learned codec.

| Property | Measurement |
| --- | ---: |
| Source size | 8,170,505 bytes |
| Entire `.neura` size | 2,272,045 bytes |
| Fraction of source size | 27.8079% |
| Reduction | 72.1921% |
| Strict 30% ceiling | 2,451,151 bytes |
| Base MP4 | 2,029,706 bytes |
| Copied Opus payload | 215,410 bytes |
| Compressed model weights | 25,842 bytes |
| Per-frame decision bits | 42 bytes |
| ZIP/manifest overhead | 1,045 bytes |
| Frames using neural correction | 292/332 |

The size target is met for this **lossy 960×540 experiment**. The original-quality
target is not met merely because the file is small.

All 332 frames were decoded and compared. The error is measured on decoded
8-bit RGB arrays; these numbers are not luma PSNR, HDR quality scores or VMAF.

| Reconstruction | Global RGB PSNR | Mean frame RGB PSNR | Worst frame RGB PSNR |
| --- | ---: | ---: | ---: |
| Base at 960×540 | 41.355 dB | 41.866 dB | 37.562 dB |
| Gated neural correction at 960×540 | 41.608 dB | 42.067 dB | 37.656 dB |
| Base enlarged to source 3840×2160 | 40.575 dB | 40.872 dB | 37.012 dB |
| Gated correction enlarged to 3840×2160 | 40.636 dB | 40.903 dB | 37.012 dB |

The correction gains 0.253 dB at the training resolution but only 0.061 dB at
the source resolution. Most of the improvement over the old neural-only files
comes from the conventional base. The gate avoids regressions in 540p squared
pixel error on the measured decoder; it is not a guarantee against native-
resolution, perceptual or temporal regressions. Some individual native frames
get slightly worse. A model selected by PSNR can still cause temporal flicker.

The source and archived audio decode to identical native-layout float32 PCM:
5,312,064 bytes, SHA-256
`ece183edbc81f207686567153faf48ee67e0ce1ab57727c7bdb0515e00006b85`.
This hash uses float32 samples and therefore differs from earlier integer-PCM
hashes. Equality concerns the decoded source audio, not lossless recovery of a
pre-Opus recording or the entire original MKV container.

### Decoder cost

After five warmup frames, all remaining 327 frames were timed, including base
decoding, neural correction when enabled, and conversion to a CPU RGB array.
The complete source, GUI, audio, presentation and seeking were excluded from
these timings. These are sequential throughput measurements, not achieved
desktop playback FPS or guarantees for 60-FPS material.

| Mode | Mean frame time | P95 | Throughput |
| --- | ---: | ---: | ---: |
| Base only | 1.57 ms | 1.82 ms | 637 frames/s |
| Gated correction, RTX 4050 Laptop GPU | 26.55 ms | 31.19 ms | 37.67 frames/s |
| Gated correction, CPU with four Torch threads | 240.16 ms | 325.33 ms | 4.16 frames/s |

The GPU decoder allocated a peak of about 265 MiB of Torch CUDA memory. This
excludes process RAM, driver memory and Qt. Environment: Windows, Python 3.11.9,
PyTorch 2.5.1+cu121, OpenCV 5.0.0, FFmpeg 8.0.1. The local machine-readable
result is `runs/hybrid_mvp_report.json`, including source/archive hashes.

## Architecture and implementation

```mermaid
flowchart LR
    S[Decoded source] --> B[960×540 H.264 base]
    B --> BD[Base decoder]
    S --> T[Train bounded RGB correction]
    BD --> T
    T --> W[Compressed model weights]
    S --> G[Choose correction per frame by pixel error]
    BD --> G
    W --> G
    A[Source Opus packets] --> P[Hybrid .neura archive]
    B --> P
    W --> P
    G --> P
    P --> R[Verify and unpack compressed base/audio]
    R --> D[Decode base + optional correction]
    D --> Q[Bounded frame queue]
    Q --> V[Display using audio clock]
    R --> V
```

- `src/hybrid/enhancer.py`: 32-channel network with three depthwise/pointwise
  residual blocks. It predicts a bounded additive RGB correction and starts
  as the identity function. Compressed float32 arrays contain the exact saved
  network; loading does not use Python pickle.
- `src/hybrid/package.py`: versioned `siren-hybrid-mvp-v1` profile with exactly
  five ZIP members: manifest, base MP4, copied Ogg Opus, model arrays and gate.
  All required model bytes are included; playback does not need the source.
  Member size limits, hashes, tensor shape/type checks and CRCs catch accidental
  corruption. Hashes are integrity checks, not authentication signatures.
- `scripts/encode_hybrid_mvp.py`: source validation, byte budgeting, base
  encoding, clip-specific training, full-frame gate selection and packaging.
- `scripts/decode_hybrid_mvp.py`: sequential decoding, RGB PSNR, PNG preview and
  optional conventional viewing-copy export.
- `scripts/verify_hybrid_mvp.py`: source-hash validation, decoded-audio equality,
  all-frame training/native-resolution metrics and CPU/GPU decoder benchmarks.
- `scripts/play_hybrid_mvp.py`: minimal direct Qt viewer with pause/seek and a
  bounded background decoding queue. `scripts/launch_vlc.py` routes this profile
  to it; older NEU2 files retain their existing playback path.

ZIP is only the wrapper. The video base retains scene information, the network
stores a small learned correction, and the gate stores the encoder's decisions.
This model does not invent reliable missing 4K detail or implement a continuous
spatial field over `(x,y,t)`. Only a few decoded frames are queued. For this
first profile the compressed base/audio are extracted temporarily to disk, and
payload integrity checking loads each compressed member into RAM; long-movie
streaming and bounded encoded-payload memory are not implemented yet.

## Reproduce

Use the existing Python environment with PyTorch, NumPy, OpenCV and PySide6.
FFmpeg and FFprobe must be on PATH, including libx264 and Opus support.

To train a new file from the current source:

```powershell
python scripts/encode_hybrid_mvp.py --source "13 secs test video.mkv" --output "shangchi_13s_hybrid_new.neura" --epochs 5
```

To reuse the exact base used for this experiment, add
`--base "runs/hybrid_mvp_base.mp4"`. The encoder refuses an existing output and
rejects an archive exceeding the total byte budget. It saves training settings
and elapsed time in an adjacent `.training.json` file. Seed 2026 and a fixed
architecture aid repeatability; CUDA/toolchain differences can still change
training results. The already-saved artifact, weights and hashes are the exact
reconstruction reference for the measurements above.

```powershell
python scripts/verify_hybrid_mvp.py "shangchi_13s_hybrid_mvp.neura" --source "13 secs test video.mkv"
python scripts/decode_hybrid_mvp.py "shangchi_13s_hybrid_mvp.neura" --source "13 secs test video.mkv" --preview "runs/hybrid_preview_new.png"
python -m pytest tests/test_hybrid_mvp.py tests/test_adaptive_neura.py -q
```

The initial slice requires 16:9, 8-bit SDR, nominal constant frame rate, exactly
one video track and one stereo 48 kHz Opus track starting near zero. It rejects
HDR/10-bit inputs and extra tracks rather than silently dropping them. It does
not support source timestamps for arbitrary VFR streams, HDR10+, Dolby Vision,
Atmos/DTS:X, subtitles, attachments or bit-exact restoration of the source file.
Timing-tag checks are preliminary; broad timestamp validation is still needed.

## Next experiment and decision gates

1. Compare a conventional base-only archive and the hybrid at the **same entire
   archive size**, including model/audio/manifest bytes. The present comparison
   uses the same base and is an ablation, not evidence of superior compression.
   Reject the neural layer if allocating its bytes to the base wins.
2. Move to a 1920×1080 base, compare at native 4K, and optimize the gate for that
   native target. Record visual failures, motion consistency and perceptual
   metrics before claiming source-like quality.
3. Investigate selective spatial residuals and a joint rate–distortion–decode-
   cost allocator. Compare ROI bits, a compact neural correction, and extra
   base bitrate; implement only components that improve the measured frontier.
4. Add clip-independent lightweight enhancement or distilled/int8 execution,
   then measure complete playback, dropped frames, RAM, energy and seek latency
   on a CPU laptop and a mobile device.
5. Validate on several independent clips and content classes, with native
   resolution curves and matched modern-codec controls. Only then assess which
   mechanism provides a research contribution worth extending toward a paper.

The current network, per-frame gating, copied audio and container are known
building blocks. Their integration is not, by itself, a defensible novelty or
patent claim. The candidate research contribution is a measured improvement
from content- and hardware-aware allocation among layers; it remains a
hypothesis requiring prior-art review and experiments.
