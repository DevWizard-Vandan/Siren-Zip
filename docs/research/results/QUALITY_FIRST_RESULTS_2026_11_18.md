# Quality-first archive search results, 18 November 2026

The conversation preview needs **39.16%** of its original compressed size at
the smallest tested setting that passed the quality screen. Its best tested
option within 30% fell short. The result turns the size target into a decision
that can be checked per file.

The [frozen protocol](../protocols/QUALITY_FIRST_PROTOCOL_2026_11_18.md) ranks complete
archives by actual bytes. Each scored point uses native reconstruction,
every-frame metrics and a source-free decode hash. The thresholds are 40 dB
global RGB PSNR, 95 mean VMAF, and 90 fifth-percentile VMAF. Original WebM
bytes remain the denominator for both clips. The lossless BT.709 references
only supply aligned samples for comparison. These are silent conventional
AV1 trials.

## Conversation preview

| Requested CQ | Complete bytes | RGB PSNR | Mean VMAF | 5th-percentile VMAF | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| 44 | 1,231,676 | 38.22 dB | 91.68 | 90.16 | Below screen |
| 39.5 | 2,074,315 | 39.71 dB | 94.07 | 92.99 | Below screen |
| 38.562 | 2,347,324 | 39.99 dB | 94.45 | 93.42 | Below screen |
| 38 | 2,469,105 | 40.12 dB | 94.60 | 93.55 | Below screen |
| 37 | 2,781,443 | 40.43 dB | 94.9634 | 94.03 | Below screen |
| 36 | 3,147,523 | 40.74 dB | 95.30 | 94.37 | Passes |

The original has 8,037,978 bytes. The passing 601-frame archive needs 736,130
bytes more than the 2,411,393-byte ceiling. The unrounded 94.9634 result at
CQ 37 remains below the threshold. The search stops at the first passing
point in measured size order. Encoded choices larger than that point are
retained without full quality scores. A pass recommends viewing review.

## Boxing Practice preview

| Requested CQ | Complete bytes | RGB PSNR | Mean VMAF | 5th-percentile VMAF |
| --- | ---: | ---: | ---: | ---: |
| 62.288 | 1,486,586 | 32.55 dB | 64.37 | 59.59 |
| 59.5 | 1,768,361 | 33.59 dB | 71.56 | 67.82 |
| 56 | 2,232,464 | 34.93 dB | 79.64 | 76.67 |
| 50 | 3,399,120 | 37.32 dB | 90.20 | 88.30 |
| 46 | 4,498,935 | 38.89 dB | 94.88 | 93.67 |
| 45 | 4,832,370 | 39.21 dB | 95.75 | 94.52 |

None of the six tested archives passed the full screen. The largest trial
used **96.30%** of the original 5,018,161-byte WebM file. It passed both
VMAF thresholds and missed the 40 dB RGB PSNR threshold. The pipeline
recommends keeping the original for these tested settings. These results
refer to the 255-frame SDR preview and the selected hardware encoder ladder.

## Playback regression at abrupt cuts

The `PublicCuts.neura` fixture is a constructed 360-frame 720p60 sequence
from three public-domain Xiph sources. Its zero-based cut frames are 120
and 240, and the two encoded keyframes are 0 and 240. The test therefore
covers a cut inside a keyframe interval and one at a keyframe.

All eight randomly ordered seek targets matched their sequential RGB hashes,
including the three frames around each cut, the first frame and the last.
Both Windows offscreen player runs reached the final frame, completed three
paused seeks and shut down cleanly. The player submitted 354/360 frames while
other experiment jobs were running and 359/360 frames after those jobs ended.
The seek hash test isolates decoder correctness. The player runs measure Qt
frame submissions without physical monitor presentation.

```powershell
python scripts/verify_archive_seeks.py runs/seek_cuts_2026_11_18/PublicCuts.neura --frames 240 119 121 239 359 120 241 0 --output runs/seek_cuts_2026_11_18/recheck.json
```

The fixture is a playback regression. Its constructed source does not add
an independent compression rate point. Source ranges, encoding commands,
archive hashes and seek receipts are under `runs/seek_cuts_2026_11_18/`.
Search reports and candidate receipts are under `runs/quality_first_2026_11_18/`.
