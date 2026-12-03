# Matched-size AV1 follow-up

30 November 2026

The native two-pass libaom candidate on vidyo4 met the numerical screen at 29.17% of the source size. The 4K60 Boxing Practice candidate improved at the same ceiling and fell short of the screen. Both candidates use conventional AV1. The films and transformed non-public media stay in the local benchmark workspace.

| Source and encoder | Archive bytes | Source % | RGB PSNR (dB) | VMAF mean | VMAF p5 | Selected encode time |
|---|---:|---:|---:|---:|---:|---:|
| vidyo4, NVENC AV1 | 2,347,324 | 29.20% | 39.99 | 94.45 | 93.42 | Earlier control |
| vidyo4, two-pass libaom | 2,344,511 | 29.17% | 42.68 | 96.15 | 95.33 | 173.9 s |
| boxing, NVENC AV1 | 1,486,586 | 29.62% | 32.55 | 64.37 | 59.59 | Earlier control |
| boxing, two-pass libaom | 1,484,483 | 29.58% | 37.99 | 89.79 | 82.37 | 448.8 s |

One earlier vidyo4 trial used 2,278,748 bytes (28.35%). It passed the picture screen and fell 2.92% below the fixed matched-size ceiling, so it is reported as a separate quality point.

All attempts used four libaom threads, native geometry, the earlier BT.709 references and the original compressed WebM byte denominator. The reporting rule uses actual complete bytes at or below the ceiling and at most 2% below it. All three video outputs were audited every frame. Independent source-free RGB hashes matched. The inputs are silent, so exact audio is validated separately on the timing fixture. Encoder timings are local wall times and overlapped document and validation work.

Picture screening requires global RGB PSNR at least 40 dB, mean VMAF at least 95 and fifth-percentile VMAF at least 90. The 720p result qualifies for a blinded viewing check. The original remains available for playback and archive selection. Keep the Boxing Practice source.

Reproduce from the Siren-Zip workspace with an unused output folder.

    python scripts/reproduce_eri_matched_av1.py --output-dir runs/eri_matched_repeat

Review the attempt summaries for [Vidyo4](../evidence/matched_av1_vidyo4.json) and [Boxing](../evidence/matched_av1_boxing.json). Full per-frame output, encoder logs, and matching media remain in the local run or E9 evidence packet.
