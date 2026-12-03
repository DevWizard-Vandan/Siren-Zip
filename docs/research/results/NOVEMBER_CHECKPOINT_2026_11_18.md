# Siren-Zip checkpoint, 18 November 2026

The next practical target is to spend the storage budget on difficult shots
while preserving original timing and audio. Measure the weaker parts of each
clip before choosing an encoder setting. The course submission is 12 December.

Follow-up measurements are in the [completed matched-size 4K comparison](ARCHIVAL_ENCODER_RESULTS_2026_11_18.md)
and the [segment allocation screening](SEGMENT_ALLOCATION_RESULTS_2026_11_18.md).
The [jury rehearsal runbook](../../jury_2026_11_18/JURY_RUNBOOK.md) accompanies the
editable slides, technical brief and public comparison backup.
The [quality-first search](QUALITY_FIRST_RESULTS_2026_11_18.md) records the
smallest tested candidate per source and exact seeking around scene cuts.
The [storage comparison](STORAGE_COMPARISON_2026_11_18.md) measures ZIP and
RAR on four compressed sources and verifies a standard MP4 export.
The [EDI measurement handoff](../../project/EDI_RESOURCE_MEASUREMENT_RUNBOOK.md) gives the
team a reproducible whole-system playback and training energy procedure.

## Timing and archive loading

Version 5 preserves a rational video start with audio anchored at time zero.
It keeps the old zero-start profile readable. The encoder and the independent
audit check the source's timing, the stored offset, and the copied audio.

Repackaging the Thor reference preserved its original 41 ms video start. The
complete archive grew from 7,672,974 to 7,672,997 bytes. Compressed video and
audio member bytes match exactly. All 312 frames and the decoded AAC samples
passed comparison. The current window reached frame 311 and completed three
paused seeks in a contended local Qt run. Application timings differ from
physical display and sound output timings. The source also completed an
independent source-free reconstruction with the same RGB digest as the audit.

A second 48-frame synthetic case went through the normal encoder and audit
with a 250 ms video start. It passed the numerical screen at 110,069 bytes
out of 372,349 source bytes. The packaged player reached frame 47 and completed
all three paused seeks. Both cases retain their per-frame evaluation files.

The readers now copy media to temporary files in 1 MiB chunks and verify its
SHA-256 during the copy. For a synthetic 128 MiB stored member, a full member
read peaked at 128.05 MiB of traced Python allocations. The new reader open
and hash readback peaked at 2.03 MiB. Both verified the same payload digest.
This measures Python allocations during extraction. The player still needs
temporary storage and reads the payload in full before opening the decoder.

The local test suite passed 82 tests. The live-streaming tests emit warnings
about deprecated WebSocket interfaces and pending tasks during teardown.
The desktop packet includes the public 720p archives, identical AV1 MP4
payloads for Android and the new synthetic timing test. Windows passed a local
packet smoke test. Additional device results remain to be collected.

## Quality in the hardest shots

These are four actual 4K archive results for the same user-supplied excerpt.
They include identical copied AAC and the version 5 timeline. Every score
covers the reconstructed frames after reopening the archive.

| AV1 configuration | Complete bytes | Native RGB PSNR | Mean VMAF | 5th-percentile VMAF | Final 24 frames mean VMAF |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVENC p7, original peak and buffer | 7,672,997 | 39.94 dB | 89.90 | 56.94 | 55.57 |
| NVENC p7, wider peak and buffer | 7,181,548 | 40.52 dB | 92.10 | 70.05 | 70.56 |
| libaom two-pass, first attempt | 8,233,355 | 41.62 dB | 94.53 | 77.37 | 91.89 |
| libaom two-pass, second attempt | 7,709,850 | 41.21 dB | 93.39 | 75.43 | 90.31 |

The wider NVENC result uses 6.40% fewer bytes than the original and improves
every reported quality measure on this clip. All five fitting attempts missed
the preregistered 2% size tolerance, so this smaller file is a diagnostic
result. The first libaom encode uses 7.30% more bytes than the original and
took 923 seconds for both passes. The second libaom encode reduces that
difference to 0.48%. It raises mean VMAF by 3.49 and the final 24 frames by
34.74 points. It took 991 seconds across both passes. This is close to the
same complete byte budget and exceeds the strict ceiling by 36,853 bytes
when both archives carry version 5 timing. All four configurations fall short
of the default mean or fifth-percentile VMAF thresholds, so the audit recommends
keeping the original source.

The [matched libaom protocol](../protocols/ARCHIVAL_ENCODER_PROTOCOL_2026_11_12.md) is complete.
The first two diagnostics above exceeded the strict ceiling. The third attempt
fit and passed the relative quality criteria. It is reported with the timed
wrapper, exact audio and measured playback in the follow-up comparison.
The [wider buffer protocol](../protocols/AV1_BURST_PROTOCOL_2026_11_18.md) is complete with
no in-tolerance point.

The [1080p replication](AV1_BURST_REPLICATION_2026_11_18.md) audited all 450
frames in each result. Both settings missed the 2% tolerance at the same
4,056,485-byte ceiling. The closest limited result was 3,957,721 bytes, with
32.54 dB PSNR, 65.26 mean VMAF and 55.11 fifth-percentile VMAF. The wider
result was 3,846,300 bytes, with 32.53 dB, 64.30 mean VMAF and 55.47
fifth-percentile VMAF. Both retained exact audio and a matching source-free
RGB digest. The wider setting fell short of the proposed quality improvement
on this clip. Keep the existing default and compare candidate settings per
clip, with bounded fitting attempts and actual bytes recorded.

Raw evidence is in `runs/timeline_2026_11_18/`,
`runs/av1_burst_2026_11_18/`, `runs/av1_burst_replication_2026_11_18/`, and
`runs/archival_encoder_2026_11_12/`. The IEEE manuscript's existing benchmark
and Figure 2 evidence belong to the original research runs.

## Remaining checkpoints

| Dates | Deliverable |
| --- | --- |
| 18–22 November | Same-size 4K comparison and initial unused-source screen complete. Keep the refined whole-clip controls and archive quality checks. |
| 23–27 November | Expand matched whole-clip testing to unused motion and scene-cut material. Collect the desktop and Android test results and conduct viewing checks. |
| 28 November–4 December | Turn verified results into the final paper, report, slides and fallback demo. Gather cost and whole-system energy evidence and route the institutional items through the guide. |
| 5–8 December | Complete guide review and freeze the submission bundle, checksums and reproducible commands. |
| 9–11 December | Rehearse with the exact submission build and test the fallback demo. |
| 12 December | Submit. |

Test an encoder-only way to shift bits to difficult scenes first. A stronger
native AV1 control raises the bar for a temporal correction experiment. Any
correction that proceeds must earn its space against that control and fit the
measured playback budget. The device packet is linked from the repository
README. [Institutional evidence checklist](../../project/SUBMISSION_REQUIREMENTS_2026_11_12.md).
