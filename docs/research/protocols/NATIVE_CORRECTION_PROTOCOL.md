# Native correction experiment

Protocol frozen on October 2, 2026 before inspecting the new method's results.

## Research question

At a fixed complete byte ceiling, does allocating storage to known sparse
spatial corrections improve native-resolution fidelity more than assigning
that storage to AV1 alone? This is a component falsification experiment. Its
DCT transform, residual coding and error-based selection are established
techniques, and are not claimed as neural or patent novelty.

## Fixed design

- Use all five supported 8-bit SDR clips from the frozen seven-clip inventory.
  Keep the HLG input and copied-audio-infeasible screen input in the report.
- Reuse each clip's already audited 540p AV1 archive size as the **complete**
  ceiling. Neither native candidate gets a larger allowance.
- Encode and reconstruct at the source's native 1920×1080 geometry and frame
  rate. No temporal subsampling or source-size inflation.
- Preserve the identical copied AAC payload. Independently hash decoded
  float32 samples against the source for both candidates.
- Full-budget control: libaom AV1, CPU-used 4, two passes, four requested
  encoder threads. Count audio and the playable container.
- Corrected candidate: reserve 3% of the non-audio allowance for residuals;
  charge an additional 1,024 bytes before fitting its AV1 base. Use the same
  AV1 implementation, settings, frame count and native geometry.
- Corrections: up to 64 candidate 16×16 tiles per frame, four low-frequency
  DCT coefficients per RGB channel, quantization step 4. Rank by measured
  native RGB squared-error reduction, retain a fitting compressed prefix,
  and audit all combined corrections. Remove corrections from any frame
  whose combined native error regresses against its own base.
- Charge the actual entropy-coded records and actual manifest/container bytes.
  Report unused budget and achieved size differences. Do not add padding to
  manufacture equal sizes. Codec fitting permits up to 1% underspend.

## Measurements

Evaluate every aligned frame, not a handpicked subset. Save per-frame RGB
error, global/mean/worst PSNR, frame counts, record counts, archive checksums,
commands, actual bytes and independent audio equality checks.

Record CPU timings for separate sequential passes with and without correction
after five warmup frames. Report mean, p95, p99 and the fraction exceeding
16.67 ms. Limit OpenCV operations and BLAS to four threads. OpenCV's FFmpeg
decoder threading is **not capped by this setting**; this is not a four-core
or modest-device benchmark. Exclude GUI, audio and display, and do not infer
end-to-end 60-fps playback from average throughput.

For VMAF/float-SSIM, stream actual decoded RGB plus corrections into FFmpeg.
Both native candidates use the same inverse BT.601 RGB matrix to restore
limited-range YUV code values from OpenCV's compatibility RGB, tagged BT.709,
frame-index timebase and full-frame VMAF v0.6.1 evaluation. Inspection found
that OpenCV's RGB conversion uses BT.601 even for these tagged HD sources;
the inverse matrix is required to avoid introducing an extra matrix mismatch.
RGB clipping/rounding remains, so this is a separate reconstructed-RGB metric
protocol rather than the direct compressed base's original YUV samples.
This avoids accidentally measuring the base MP4 while claiming correction
quality. It differs from the earlier direct-base-YUV metric pipeline; compare
the two native candidates within the new protocol.

## Interpretation

A gain over the candidate's own base is an ablation, not evidence of better
compression. The full-budget AV1 comparison is the relevant storage test.
Where achieved bytes differ, show both values and avoid claims of exact
matched-rate superiority or BD-rate. One rate on five short development clips
does not establish perceptual equivalence, generalization or novelty.

If corrections fail to justify their storage and decoder cost, discard this
configuration as the principal research contribution. Preserve the negative
result. Any new allocator, representation or neural correction requires a
new frozen protocol, relevant prior-art comparisons, additional rate points
and held-out clips.

## Reproduction

From the project root:

```powershell
python scripts/benchmark_native_corrections.py
python scripts/measure_archive_perceptual.py
python scripts/measure_native_decode.py
python scripts/summarize_native_corrections.py
```

Completed output is in `runs/native_corrections_2026_10_02/`. Resume verifies
archive/frame-audit hashes. Changed experiment settings require a new output
directory. The method needs only its archived base, corrections and audio
to decode; the source is used at encoding/evaluation, not playback.
