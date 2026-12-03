# Fitted filter development screen — 12 November 2026

Frozen before inspecting candidate scores. This screen tests whether a cheap
clip-fitted correction warrants a new encoding and held-out study.

## Motivation and mechanism

The earlier fixed DCT allocation lost to giving the bytes to native AV1. The
32-channel neural correction has a material model and compute cost. Test a
smaller linear alternative before fitting another network.

Fit one 3x3 spatial kernel and one bias per RGB channel to source-minus-base
error using ridge regression. Training samples use every eighth frame and a
16-pixel grid, starting at pixel (0, 0), including replicated borders. Features
are eight neighbor-minus-center differences, the center and a constant one.
The penalty is 0.01 per sample for the first nine features and 1e-6 for bias.
Spatial taps are int16 Q12, biases int16 Q8. The model occupies 64 bytes,
including its magic. Reconstruction uses replicated borders, exact integer
accumulation in float64, rounding half up and uint8 clipping. Fit only at encode
time. The decoder requires the stored coefficients, gate, AV1 and copied audio.

The encoder evaluates the quantized filter on every full native frame. Store
one enable bit per frame when its RGB squared error is strictly smaller than
the unchanged base. This gate has access to the source at encoding time.
Report both always-on and gated errors so selection gains remain visible.

## Frozen inputs and accounting

Use the five successful AV1 20% points in the October 9 rate-sweep report.
Verify its report hash, each source hash and each base archive hash. These are
development clips, previously used for design. All have native SDR BT.709
limited-range decoding under the existing explicit RGB conversion contract.

Keep each compressed AV1 payload and copied AAC byte-identical. Version 4 of
the experimental sparse container adds filter.bin and filter_gate.bin. Charge
the complete archive, including ZIP entries, manifest, coefficients and gate.
Record whether the candidate still fits the original 20% source ceiling. Keep
an over-budget outcome as a failed accounting screen. Preserve legacy formats.

This is a same-base component screen. The filtered archive spends additional
bytes from any unused allowance. Even a favorable result does not establish a
matched-byte codec improvement. A promotion requires newly fitted conventional
controls that can use those bytes, several rates and unused evaluation clips.

## Measurements and decision

Independently decode the stored archive through the normal reader. Audit all
native RGB frames, exact decoded AAC, reconstructed-RGB VMAF v0.6.1 and float
SSIM. Compare baseline metric hashes with the prior records. Record frame
selection, byte breakdown, fitting time and source-free reconstruction hash.

Audit clarification after the first baseline recheck stopped: full VMAF logs
include measured processing throughput in `fps`. Verify the old log's stored
hash and compare all decoded RGB bytes and all JSON quality fields exactly,
excluding only that wall-clock throughput field. Preserve and hash both logs.
The interrupted run is retained in a separate directory. Filter parameters,
inputs, thresholds and metric calculations remain as frozen above.

Time sequential base decoding plus RGB conversion and decoding plus actual
gated filter separately, with four OpenCV/PyAV/BLAS threads. Exclude the first
five frames from timing summaries. Record mean and p95. This excludes GUI,
audio and presentation, and the sequential timing order remains a limitation.

Promote only if all five candidates fit the ceiling, at least three improve
pooled native RGB PSNR by 0.10 dB, mean VMAF change is nonnegative, no clip loses
more than 0.20 VMAF, and the increase in p95 decode time is at most 8 ms on
every clip. These are development screening criteria chosen for this project.
If they fail, document the outcome and retire this candidate. Do not tune the
frozen settings to turn these five clips into a successful result.

## Closest known mechanism

AV1 already specifies Wiener and self-guided restoration filters, so a fitted
spatial filter is an established component. Our screen is an external RGB
postfilter after the standard decoder. General adaptive filtering and storing
filter coefficients do not establish novelty. [AV1 decoding specification](https://aomediacodec.github.io/av1-spec/)

## Reproduction

```powershell
python -m pytest tests/test_fitted_filter.py tests/test_sparse_residual.py tests/test_media_capture.py -q
python scripts/experiment_fitted_filter.py
```

Reports are written to runs/fitted_filter_2026_11_12. Completed cases may be
reused only after configuration, source, archive, frame CSV and VMAF log hashes
match. Interrupted cases require a fresh case directory, preserving partials.
