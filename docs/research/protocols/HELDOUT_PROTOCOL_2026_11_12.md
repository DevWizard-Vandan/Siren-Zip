# Unused-source evaluation protocol — 12 November 2026

Freeze this protocol before producing new codec quality results. Use the full
Johnny and KristenAndSara WebM files from Xiph's test-media collection. The
catalog labels these sequences public domain. Both sources were first acquired
for this study on 12 November. They were absent from the development clips.
[Xiph catalog](https://media.xiph.org/video/derf/)

Both downloaded files contain VP9 8-bit 1280×720 video at 60 fps, 601 decoded
frames and no audio. Preserve every frame. Their original compressed sizes,
6,654,698 and 7,132,374 bytes, define the storage denominators. These two
conversation sequences provide limited content diversity.

## Color and preservation

The files declare limited range but omit matrix, primaries and transfer tags.
Define a controlled BT.709 interpretation for this evaluation. Preserve decoded
YUV420 samples losslessly into FFV1 while explicitly adding BT.709 tags. Compare
full decoded planar byte counts and SHA-256 hashes with the original VP9 files.
Save both original and normalized reference hashes and all commands. The
assumed color interpretation is an acquisition limitation. It does not establish
the original authors' intended color rendering. No resizing, frame dropping,
new source compression recipe or synthetic audio is used.

## Frozen coding and measurements

Use native AV1 with the existing libaom cpu-used=4 two-pass settings, four
encoder threads, at 20% and 30% of each original VP9 file. Use the existing
complete-archive fitter, 1% fit tolerance and up to 12 attempts, reserving 1,024
bytes for the experimental wrapper. Require final complete size at or below
the ceiling and at most 2% below it. Retain failed fits. Save actual byte sizes.

Store no fitted correction. The existing version-3 .neura reference contains
AV1 plus a zero-record residual and its manifest, using the silent layout.
Archive source identity refers to the normalized reference for the comparison
viewer. The acquisition manifest separately identifies the original VP9 storage
denominator. Count every archive byte, use no padding and declare the distinction.

Audit all frames under the explicit BT.709 RGB contract. Record pooled native
RGB PSNR, frame CSVs, VMAF v0.6.1 and float SSIM from actual reconstructed RGB.
The audio result is not applicable because these sources have no audio.
Verify normal reader source-free decoding against the metric RGB hashes.

This evaluates conventional reference generalization to unused sources. The
retired fitted filter is excluded by its completed development decision. Neural
method generalization and a new compression advantage remain separate research
questions. Keep these conditional-color, silent results distinct in the paper.

## Reproduction

```powershell
python scripts/evaluate_unused_sources.py
```

The runner stores acquisition receipts in datasets/heldout_2026_11_12 and
results in runs/heldout_2026_11_12. Reuse requires unchanged input, archive,
frame-audit and metric hashes. Preserve incomplete media/encode attempts when
recovering from interruption.
