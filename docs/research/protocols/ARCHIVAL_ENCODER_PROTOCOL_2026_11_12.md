# Archival encoder checkpoint: frozen 12 November 2026

Question: does spending more encoding time improve native 4K reconstruction
at the same complete storage ceiling as the fast Thor demonstration?

This is an encoder engineering comparison, not a new neural codec claim.
Existing native development/unused-source benchmarks remain frozen.

- Source: user-supplied `Thor Arrives In Wakanda.mp4`, SHA-256
  `a4b953490a9f016baf17fdb1fd4850a500e87c64870aa6062e911dafd948f681`.
- Native 3840 x 2160, 312 frames, 24000/1001 fps, explicitly tagged limited
  BT.709 8-bit YUV420. Keep the exact copied AAC representation.
- Comparator: existing NVENC AV1 p7 HQ demonstration, 7,672,974 complete bytes,
  39.940215 dB global RGB PSNR and 89.899081 mean reconstructed VMAF.
- Candidate: libaom AV1, cpu-used 4, row multithreading, two-pass rate control,
  four encoder threads, same geometry and color contract, zero corrections.
- Candidate complete byte ceiling: 7,672,974 bytes; reserve 1,024 bytes during
  control fitting; require final underfill no greater than 2%. No padding.
- Evaluate every frame with the existing native RGB and actual-reconstruction
  VMAF/float-SSIM protocols. Independently decode without the source and compare
  the full RGB hash. Verify copied decoded audio samples exactly.
- Report actual total bytes, achieved ratios, mean and fifth-percentile VMAF,
  pooled RGB PSNR and encoder-only elapsed time. No BD-rate from two points.
- An engineering promotion requires at least +0.25 dB pooled RGB PSNR and
  +1.0 mean VMAF, no fifth-percentile VMAF regression greater than 2.0,
  matching audio and source-free reconstruction, and the byte/geometry gates.
- If fitting or quality fails, retain the attempt and report the failure.

The movie is user-selected demonstration material. A successful result must
subsequently be tested on independent diverse material, with repeated runtime
measurements and viewing checks. Numerical quality does not establish subjective
transparency or patent novelty. Original video starts at 0.041 s while audio
starts at 0 s; this experiment compares frame-index-aligned coding quality and
does not establish preservation of that original A/V offset or hardware sync.

Primary implementation references: [FFmpeg libaom options](https://ffmpeg.org/ffmpeg-codecs.html#libaom_002dav1),
[AOM encoder guide](https://aomedia.googlesource.com/aom/+/refs/heads/main/doc/dev_guide/av1_encoder.dox).
