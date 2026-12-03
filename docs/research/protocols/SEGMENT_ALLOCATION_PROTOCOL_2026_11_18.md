# AV1 segment allocation experiment, 18 November 2026

Compare a fixed encoder setting with an encoder that reserves more bytes for
the lowest-quality segments. Both outputs use the existing AV1 archive reader.

- Development case is the Thor excerpt. Unused sources are the Xiph `vidyo4`
  WebM and the Netflix Boxing Practice WebM preview. Freeze their file hashes
  and keep the original compressed bytes as the denominator. Compare decoded
  frames at the native resolution of each acquired file. The Netflix file is
  an 8-bit preview. Local transformed outputs stay out of the device packet.
- Give Thor the same 7,672,997-byte ceiling as the timing-aware fast encode.
  Give each unused source 30% of its original compressed file size. Charge
  the final MP4, copied audio if any, manifest, and all archive framing.
- Divide the clip into equal-length frame ranges, each nominally two to
  three seconds. Use the same boundaries for both segmented arms. Encode
  each segment with NVENC AV1 p7, HQ, no B frames, and CQ values 20 through
  56 in steps of six. Compare with a single whole-clip encode at the best
  fitting CQ on the same grid. Preserve frame indices and native geometry.
- Evaluate each segment candidate using decoded YUV VMAF at every frame.
  The fixed setting uses one CQ across the segments, choosing the best
  weighted mean within its budget. The adaptive setting maximizes the lowest
  segment mean, breaking ties by frame-weighted mean and then total bytes.
  Reserve 4 KiB for final framing during selection, and verify actual bytes
  after assembling the archive. Do not pad files to match the budget.
- Independently audit the assembled archive with the same native RGB,
  reconstructed VMAF, copied audio and source-free RGB digest used earlier.
  Check every decoded frame and validate the assembled packet timestamps.
- Classify a pair as size matched when both complete files are within 2%
  below the ceiling. Also detect a Pareto improvement when the adaptive file
  uses no more bytes and gains at least 2 fifth-percentile VMAF while losing
  at most 0.25 mean VMAF and 0.10 dB RGB PSNR. Both frozen unused sources must
  be attempted. Report failures, achieved sizes and quality on each source.

The source previews lack explicit color matrix and transfer tags. The
reference preparation stores their decoded planar samples losslessly and
interprets them as limited-range BT.709. Report the nominal 60 fps reference
clock and original compressed denominator along with the metrics.
