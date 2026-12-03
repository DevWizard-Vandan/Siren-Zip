# Archive bitrate burst experiment — 18 November 2026

The fast Thor AV1 archive allocates quality unevenly. Its final 24 frames
average 55.57 VMAF and 105 of 312 frames score below 90. Test whether relaxing
the instantaneous bitrate constraint redistributes bytes toward difficult shots.

- Compare the timing-aware fast NVENC archive against a second NVENC archive
  at its complete 7,672,997-byte ceiling, with at most 2% underfill.
- Reuse the source, native geometry, copied AAC and version 5 timeline. Use
  the same p7/HQ/VBR/full-resolution multipass options. Raise the peak
  request to 10 Mb/s and buffer request to 20 Mb, fixed across fitting attempts.
- Fit only average requested bitrate. Start at 4 Mb/s, use at most five
  attempts, and record actual complete sizes. Stop on the first fit. If an
  attempt overfills, adjust bitrate down based on actual video bytes and the
  unchanged payload and framing cost. Apply the same rule to underfill.
- Audit every frame and copied audio, then reproduce the RGB digest with the
  source absent. Require a +2.0 improvement in fifth-percentile VMAF, mean
  VMAF no more than 0.25 lower, and pooled RGB PSNR no more than 0.10 dB lower
  to justify a further study. Record a result for the final 24 frames as a
  diagnostic. A separate original-quality screen remains at the prior defaults.

This test studies one selected action clip and the bundled encoder settings.
Any improvement needs independent verification on more varied sources.
