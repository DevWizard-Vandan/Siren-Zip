# Wider AV1 rate control on a second clip — 18 November 2026

The Thor candidate with a wider bitrate buffer measured better on every
reported metric while using fewer bytes. It missed the original 2% size
matching tolerance. Check whether the direction repeats on the 1080p
fast-action development clip, which was outside the Thor experiment.

- Input `02_fast_action.mp4`, SHA-256
  `f64d0c91d11e3a7154a7c6a899604f6d4cdea8216d9bd6272c50bf0e92f4f832`.
  Use all 450 native 1080p frames, explicit BT.709 and identical copied AAC.
- Common complete ceiling 4,056,485 bytes (20% of this compressed source).
  Use AV1 NVENC p7 HQ VBR with full-resolution multipass in both cases.
- The limited setting uses peak and buffer factors 1.125 and 2.5 times the
  requested average. The wider setting uses factors 2.5 and 5. These factors
  scale the initial Thor settings to the second clip's bitrate.
- Fit the average by actual complete archive bytes. Start at 85% of video
  allowance per second, take up to six attempts per setting and choose the
  first result within 2% of the ceiling. If no point fits the tolerance,
  audit the closest point under budget and label that result diagnostic.
- Compare pooled native RGB PSNR and every-frame reconstructed VMAF. Require
  the wider setting to gain at least 2 VMAF at the fifth percentile while
  losing no more than 0.25 mean VMAF and 0.10 dB. Verify decoded audio and
  source-free reconstruction. Both arms must fit the size tolerance before
  treating the result as a matched-budget replication.

This is an already-used development source. Independent content is still
needed before any production default change.
