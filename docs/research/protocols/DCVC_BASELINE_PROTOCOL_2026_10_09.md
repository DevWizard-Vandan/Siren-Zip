# Established neural baseline protocol — October 9, 2026

Selected DCVC-RT (CVPR 2025) as an established pretrained actual-bitstream
baseline. Source revision: `cbdae87a5445114cdc7f48816da63ea80bdeac40` in the
[authors' repository](https://github.com/microsoft/DCVC/tree/cbdae87a5445114cdc7f48816da63ea80bdeac40/DCVC-family/DCVC-RT).

The published checkpoint endpoints returned HTTP403 here. The user provided
local `cvpr2025_image.pth.tar` and `cvpr2025_video.pth.tar`; local copies and
SHA-256 hashes are frozen in each execution configuration. Strict model state
loading uses the author's `weights_only=True` loader. Names and successful
state loading do not independently authenticate the original download.

## Frozen development experiment

- All five eligible 1080p SDR development clips, every source frame.
- Native decoded YUV420 samples independently hash-matched between FFmpeg and
  PyAV; retain limited-range BT.709 interpretation and original rational fps.
  Raw intermediate bytes are never the source-size denominator.
- Four original QP settings: 0, 21, 42, 63 for both image and video models.
- Original author's test code with actual bitstream writing and re-decoding,
  one GPU worker, initial I-frame, intra period -1, reset interval 64 and
  recommended zero threshold 0.12. Save actual decoded YUV files for independent
  native RGB/VMAF audits. No inference-only estimated rate is accepted.
- The 12-frame, QP32 test is a runtime smoke check, not a full-clip rate result.
- Local runtime: RTX4050 Laptop GPU, 6GB; Python3.11.9, PyTorch2.5.1/cu121;
  original entropy extension compiled with installed MSVC2019. The source was
  not modified. It was built directly in-place despite the newer package's
  Python>=3.12 declaration. This is an explicitly adapted local run, not a
  reproduction of the documented Python3.12/PyTorch2.6/CUDA12.6 environment.
- No CUDA toolkit was found. Use the author's pure-PyTorch CUDA fallback;
  do not compare its latency with published fused-kernel speed claims.
- Round-trip checks of the original entropy coder cover one/two coder modes
  and positive/negative bypass symbols. Native GPU smoke passed with both
  supplied models loaded; full-clip results remain subject to actual audits.

## Storage and metric accounting

Report actual neural bitstream bytes, a dependency-backed ZIP payload including
the identical copied AAC and manifest, and both required model sizes/hashes.
Do not label that ZIP a standalone `.neura` file or imply current GUI support.
Its required models total **265,663,315 bytes** in the provided representation.
For the standalone archival objective, report at least payload bytes plus both
model files; this is a conservative lower bound before model-member framing
and any other clip-specific dependencies. Shared-model collection accounting
is separate and must include each unique model once. Bitstream-only curves
must be labeled as excluding model dependencies, not standalone storage gains.

Upstream YUV weighted/mean-frame PSNR and floating reconstructions are not the
project's pooled native RGB PSNR. Independently audit the actual written uint8
decoded YUV, convert limited BT.709 to full gamma-encoded RGB, and measure all
aligned frames. Use the same reconstructed-RGB inverse BT.709 VMAF v0.6.1/
float-SSIM path as conventional controls. Save hashes and frame logs.

The codec's baseline-only decoded-file name assumes 30fps for its kbps suffix;
that suffix is not a measured rate for these clips. Derive durations from the
source rational fps and bytes from actual files. Conventional AV1/HEVC retain
their normal prediction/GOP configurations; DCVC uses its native low-delay
configuration. QP points need not match requested conventional byte ceilings;
compare actual rates and do not extrapolate unsupported quality overlap.

This supplies an established method for comparison. It does not establish a
Siren-Zip contribution, source equivalence, patent novelty or portable player
performance. If the adapted runtime fails, record it instead of substituting
random weights, a partial clip or an estimated bitrate for completed results.

## Commands

```powershell
python scripts/prepare_dcvc_inputs.py
.runtime/dcvc/Scripts/python.exe scripts/preflight_dcvc.py
.runtime/dcvc/Scripts/python.exe scripts/run_dcvc_baseline.py
```

Configurations and model hashes: `runs/dcvc_native_2026_10_09/`.
Input sample evidence: `datasets/dcvc_native_2026_10_09/input_manifest.json`.
