# AV1 segment allocation screening, 18 November 2026

The refined whole-clip controls scored higher than adaptive segmentation on
Thor and the unused 720p conversation clip. Both adaptive files were smaller
and delivered less quality. On the unused 4K boxing preview, none of the
segment allocations fit the ceiling. Keep segment allocation experimental.

## Measurement setup

The [frozen protocol](../protocols/SEGMENT_ALLOCATION_PROTOCOL_2026_11_18.md) compares the
same NVENC p7 HQ configuration on a whole clip, common-quality segments, and
segments selected to improve their lowest mean VMAF. The fixed frame ranges
are approximately two to three seconds. The allocator charges the selected
MP4 bytes and a framing reserve, then checks the final complete archive.
Independent evaluation checks decoded frame indices, native geometry, RGB
PSNR, VMAF over all reconstructed frames, and a source-free RGB digest.

Quality-based allocation over multiple encodes has a published precedent.
Netflix's system optimizes settings across shots. This screening uses fixed
frame ranges, a different objective and a complete local storage ceiling.
[Netflix Dynamic Optimizer](https://netflixtechblog.com/dynamic-optimizer-a-perceptual-video-encoding-optimization-framework-e19f1e3a277f).

Two WebM previews outside the earlier studies were acquired and hashed. The
reference preparation assigned a nominal 60 fps clock and declared limited
BT.709 because matrix and transfer tags were absent. All **856** original
decoded YUV frames matched their respective lossless references byte for byte.
Actual original WebM sizes define the ceilings. Both sources are silent.
[Xiph test-media catalog](https://media.xiph.org/video/derf/).

- `vidyo4` is 1280×720, 601 frames, 8,037,978 original bytes and a 2,411,393-byte
  ceiling. Xiph lists it as public domain.
- Netflix Boxing Practice is 4096×2160, 255 frames, 5,018,161 original bytes
  and a 1,505,448-byte ceiling. The acquired preview decodes as 8-bit YUV420.
  The transformed outputs are for local evaluation. [Netflix source credit
  and license](https://media.xiph.org/video/derf/ElFuente/Netflix_BoxingPractice_Copyright.txt).

The coarse CQ grid was useful for selecting combinations but left a large
gap at the budget on the 720p whole clip. A separate whole-clip control ran up
to eight extra fits in the bracketing CQ interval. The 4K control also tested
CQ 63 after the coarse grid failed to fit. All original grid attempts remain
part of the record. The refined results carry separate command and file hashes.

## vidyo4 results

| Configuration | Complete bytes | Source size | RGB PSNR | Mean VMAF | 5th-percentile VMAF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coarse whole clip | 1,231,676 | 15.32% | 38.22 dB | 91.68 | 90.16 |
| Uniform segmented | 1,237,846 | 15.40% | 37.57 dB | 90.75 | 89.19 |
| Adaptive segmented | 2,178,146 | 27.10% | 39.07 dB | 93.44 | 90.84 |
| Refined whole clip | 2,347,324 | 29.20% | 39.99 dB | 94.45 | 93.42 |

The adaptive encode selected CQ 38 for the first three ranges and CQ 44 for
the last one. It used 7.21% fewer bytes than the refined whole-clip control
and lost 1.00 mean VMAF, 2.58 fifth-percentile VMAF and 0.92 dB RGB PSNR.
Both fell outside the 2% size-matching tolerance. This result establishes a
tradeoff at achieved sizes. It does not support a quality-preserving storage
win. Neither arm passed the default numerical quality thresholds.

## Boxing Practice results

The smallest pair of segment MP4 files totaled 2,219,320 bytes before final
assembly and framing. The fixed and adaptive searches returned no allocation
under the 1,505,448-byte ceiling. The original whole-clip grid also missed
the ceiling, with 2,231,658 video bytes at its weakest setting.

The extended whole-clip search produced a 1,486,586-byte archive, **29.62%**
of the compressed preview. It reproduced all 255 native frames from the
archive without the source. Its pooled PSNR was **32.55 dB**, mean VMAF
**64.37**, and fifth-percentile VMAF **59.59**. The storage target fits for
this control and fidelity falls short on the measured 4K60 preview.

## Thor development results

| Configuration | Complete bytes | RGB PSNR | Mean VMAF | 5th-percentile VMAF |
| --- | ---: | ---: | ---: | ---: |
| Coarse whole clip | 6,091,485 | 39.62 dB | 89.22 | 68.08 |
| Uniform segmented | 6,124,012 | 39.58 dB | 89.06 | 68.19 |
| Adaptive segmented | 7,407,695 | 40.18 dB | 91.46 | 75.76 |
| Refined whole clip | 7,654,173 | 40.91 dB | 93.78 | 77.82 |

All four retained native geometry, the 41 ms video start, 312 frames and
identical copied AAC samples. Source-free RGB digests matched the audited
frames. The adaptive file fell 3.46% below the 7,672,997-byte ceiling.
Compared with the refined whole-clip encode it saved 3.22% of bytes and lost
2.32 mean VMAF, 2.05 fifth-percentile VMAF and 0.72 dB RGB PSNR. This misses
the planned quality criteria. The refined control, the original fast encode
and the two-pass software encode are compared in the
[matched-size 4K results](ARCHIVAL_ENCODER_RESULTS_2026_11_18.md).

The current evidence favors spending the research effort on fitting and
measuring whole-clip candidates before adding a separate segment encode
stage. A future segment study should use finer operating points and natural
cut boundaries to separate allocation benefit from rate fitting and lost
prediction across forced segments.

Acquisition receipts and exact reference commands are in
`datasets/quality_holdout_2026_11_18/manifest.json`. Run receipts, metric logs
and measured archives are under `runs/segment_allocation_2026_11_18/`.
