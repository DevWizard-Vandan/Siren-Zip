# Siren-Zip technical brief for the EDI jury

Vandan Sharma, Aksh Upase, Prathamesh Upase and Om Tundurwar  
Vishwakarma Institute of Technology, Pune  
Evidence through 18 November 2026

## Objective and implementation

The team investigated whether an archive can occupy at most 30% of the
already-compressed input while preserving native video geometry, frame timing,
and audio. Source-equivalent viewing quality remains the target. The file-size
denominator is the original compressed file. The numerator includes the full
archive, including copied audio, metadata, and any correction payload.

Siren-Zip packages a video base with integrity metadata in `.neura`. The player
can decode the supported archive offline and optionally display a verified
reference alongside it. The later SDR profile records a rational video start
offset relative to copied audio. Audits verify source identity, complete byte
count, frame sequence, decoded audio samples and source-free reconstruction.
Picture quality is assessed with native RGB PSNR and reconstructed VMAF.

## Measured findings

The original hybrid demonstration used 2,272,045 bytes, or 27.81% of the
compressed source, with reconstruction at 960×540. After the same bilinear
enlargement to source geometry, the gated hybrid measured 40.64 dB PSNR and
the AV1 control under the same byte ceiling measured 42.29 dB. The tested
learned correction did not earn its byte cost on this clip. The broader
conventional study completed 37 of 56 requested cases and preserved records
of the infeasible, unsupported and failed cases.

| Thor AV1 reference | Complete archive | Mean VMAF | Fifth percentile | Final 24 frames |
| --- | ---: | ---: | ---: | ---: |
| Fast GPU | 7,672,997 bytes | 89.90 | 56.94 | 55.57 |
| Two-pass software | 7,661,212 bytes | 93.28 | 75.34 | 90.17 |
| Refined GPU | 7,654,173 bytes | 93.78 | 77.82 | 76.99 |

The 30,144,476-byte Thor source contains 312 native 4K frames. The timed
software archive is 25.41% of that source. It preserves the 41 ms video
start and exact decoded AAC samples. The software configuration improves the
last 24 frames by 34.60 VMAF points relative to the fast GPU encode. The
refined GPU configuration has the highest clip-wide mean in these trials.
Both fall short of the default screen of mean VMAF ≥95 and fifth-percentile
VMAF ≥90. The objective scores support comparisons under the documented
protocol. A controlled viewing test is needed for a transparency claim.

The two unused-source controls sharpen the limit. At 29.20% of source bytes,
the 720p conversation measured 94.45 mean VMAF. At 29.62%, the 4K60 boxing
preview measured 64.37. Both are native encodes of the acquired compressed
previews. Adaptive segment allocation under the tested grid did not beat the
refined whole-clip quality on these experiments.

ZIP and RAR recovered all four sampled inputs byte-for-byte and stayed within
0.03% of their source sizes. A standard AV1 MP4 exported from the Thor archive
matches all 312 decoded archive frames, the source's AAC samples and the
41 ms video start. Its size differs by 1,505 bytes from the `.neura` file.
These comparisons show where conventional video encoding provides the savings.
[Storage and MP4 export measurements](../research/results/STORAGE_COMPARISON_2026_11_18.md).

## Reproducibility and remaining evidence

The project records archive and source hashes, actual encoder commands, the
selected attempts and per-frame metric logs. The team can show standalone
playback and seeks using the public Johnny archive, with a side-by-side MP4
as the offline backup. Tests on the additional team devices, viewing evidence
and physical A/V timing measurements remain pending.

The EDI form maps the project to **SDG 12, Sustainable Consumption**. Measured
file sizes quantify storage reduction. Whole-system and training energy
measurements remain open. The final submission requires applicable cost and
permission records, the plagiarism report, and the guide’s review and sign-off.

Supporting records are the [matched-size hybrid comparison](../research/results/MATCHED_SIZE_RESULTS.md),
[conventional rate sweep](../research/results/RATE_SWEEP_RESULTS_2026_10_09.md),
[matched-size 4K report](../research/results/ARCHIVAL_ENCODER_RESULTS_2026_11_18.md),
[unused-source and segment results](../research/results/SEGMENT_ALLOCATION_RESULTS_2026_11_18.md),
[submission requirements](../project/SUBMISSION_REQUIREMENTS_2026_11_12.md) and
[rehearsal runbook](JURY_RUNBOOK.md).
