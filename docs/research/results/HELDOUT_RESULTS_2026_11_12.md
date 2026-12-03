# Unused-source AV1 results — 12 November 2026

All four frozen native AV1 points completed on two previously unused compressed
sources. Each source contains 601 frames at 1280×720, 60 fps, with no audio.
The references use the controlled BT.709 interpretation described in the
[protocol](../protocols/HELDOUT_PROTOCOL_2026_11_12.md).

| Source | Ceiling | Complete archive bytes | Original-source ratio | Native RGB PSNR, dB | VMAF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Johnny | 20% | 1,327,498 | 19.9483% | 43.4472 | 96.0225 |
| Johnny | 30% | 1,992,727 | 29.9447% | 44.1078 | 96.3520 |
| KristenAndSara | 20% | 1,425,374 | 19.9846% | 42.5405 | 96.0657 |
| KristenAndSara | 30% | 2,128,623 | 29.8445% | 43.3439 | 96.5522 |

The storage denominators are the downloaded VP9 files, 6,654,698 and 7,132,374
bytes. Xiph's catalog labels both sequences public domain. The original files
declare limited range and omit matrix, transfer and primaries. Their decoded
YUV samples were preserved in FFV1 with explicit BT.709 tags for controlled
numerical comparison. Every decoded sample and all 601 frames per original
match the preserved references. The lossless reference sizes are excluded from
the storage denominators. [Source catalog](https://media.xiph.org/video/derf/)

Independent archive audits cover 2,404 reconstructed frames, with full per-frame
RGB CSVs and reconstructed-RGB VMAF/float-SSIM logs. Each source-free
reconstruction matches its metric RGB hash. Audio equality is not applicable
to these silent sources. All complete archives satisfy their original ceilings
and the frozen 2% maximum underfill.

These are conventional references on two conversation sequences. They extend
source coverage after the correction screen but provide limited content
diversity. The results depend on the declared color interpretation and original
VP9 acquisition encoding. Native geometry and high objective scores do not
establish subjective transparency or a new neural compression advantage.

Reproduce with `python scripts/evaluate_unused_sources.py`. Acquisition receipts
are in `datasets/heldout_2026_11_12/manifest.json`. The full report, commands,
actual encoder attempts and hash-protected evidence are in
`runs/heldout_2026_11_12/report.json` and its per-source directories.
