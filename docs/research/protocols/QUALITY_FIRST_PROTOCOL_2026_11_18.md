# Quality-first archive search, 18 November 2026

The earlier rate tests started from a fixed byte ceiling. This comparison
starts with the existing quality screen and ranks actual archives by their
complete byte counts. The answer is the smallest **tested** passing archive
for each source and configuration.

Use the two acquired compressed WebM previews and lossless BT.709 references
from `datasets/quality_holdout_2026_11_18/manifest.json`. The source denominator
is the original compressed WebM. Compare the same native frames as in the
[unused-source screen](../results/SEGMENT_ALLOCATION_RESULTS_2026_11_18.md). Both are silent.

Reuse the whole-clip AV1 NVENC preset p7, HQ, VBR constant quality and zero
B frames from that screen. Use the following finite set of requested CQ values.

| Case | CQ values |
| --- | --- |
| vidyo4 | 44, 39.5, 38.562, 38, 37, 36, 34, 32 |
| Boxing Practice | 62.288, 59.5, 56, 50, 46, 45 |

Reuse the earlier video payloads where their hashes match. Verify the full
archive, source and per-frame metric hashes before reusing a scored result.
For each new trial, package the complete archive at native geometry with the
same timeline and color contract. Reject complete outputs at least as large
as their originals. Audit smaller candidates in increasing actual size.
Stop at the first candidate that passes an independent source-free decode
and meets all three thresholds from the existing workflow:

- Native global RGB PSNR of at least 40 dB.
- Mean reconstructed VMAF of at least 95.
- Fifth-percentile reconstructed VMAF of at least 90.

Report the result relative to both the original file and the 30% target.
Keep all smaller failures and any scored candidate. If no tested smaller
archive passes, recommend keeping the original for this configuration.
The search does not establish a global minimum across codecs or settings.
The screen selects candidates for viewing review. Subjective equivalence
requires separate evidence.
