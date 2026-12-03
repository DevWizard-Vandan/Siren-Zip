# Matched-size 4K archival encoding, 18 November 2026

The third libaom attempt fit the frozen byte ceiling and passed the
[relative comparison criteria](../protocols/ARCHIVAL_ENCODER_PROTOCOL_2026_11_12.md).
It improved reconstructed quality over the fast NVENC encode on the same
312-frame Thor excerpt. Both arms use conventional AV1.

| Complete archive | Bytes with version 5 timing | Native RGB PSNR | Mean VMAF | 5th-percentile VMAF | Final 24 frames mean VMAF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast NVENC p7 | 7,672,997 | 39.94 dB | 89.90 | 56.94 | 55.57 |
| Two-pass libaom, attempt 3 | 7,661,212 | 41.17 dB | 93.28 | 75.34 | 90.17 |
| Change | −11,785 | +1.23 dB | +3.38 | +18.40 | +34.60 |

The software encode occupies **25.41%** of the 30,144,476-byte H.264 source.
It retains native 3840×2160 at 24000/1001 fps. The decoded AAC PCM samples
match exactly. A separate source-free decode matched the RGB digest from
the perceptual measurement. The selected encode took **18 min 50 s** across
two passes under concurrent workstation load. The three completed fitting
attempts total about 51 minutes, excluding the interrupted attempt and audit.

The frozen comparison used the version 3 archive at 7,661,190 bytes. The
version 5 playback copy adds 22 bytes for the original 41 ms video start,
with all media and residual member digests identical. Its local offscreen
smoke run reached frame 311, completed three paused seeks and shut down.
It submitted 255 of 312 frames while other benchmark tasks were active.
This is a correctness check under contention. Physical presentation and A/V
synchronization still require device tests.

The relative gains cleared the frozen criteria. The absolute quality screen
still falls short of mean VMAF 95 and fifth-percentile VMAF 90, so retain the
source for viewing and archival decisions. The measured performance applies
to this clip and these encoder settings.

The full byte and quality report is `runs/archival_encoder_2026_11_12/report.json`.
It includes all fitting attempts, per-frame metrics, commands and hashes.
`timeline_repack.json` and `archival_timeline_player.json` record the packaged
offset and software playback check.

## Follow-up whole-clip control

A refined NVENC constant-quality search produced **7,654,173 bytes**,
**40.91 dB**, **93.78 mean VMAF** and **77.82 fifth-percentile VMAF**.
It retained all frames, exact copied audio and the video start offset.
The final 24 frames averaged **76.99**, compared with **90.17** for libaom.
The selected GPU encode took 4.64 seconds and its cumulative completed
trial encodes took 67.0 seconds under the observed conditions. This further
control changes rate control and disables B frames. Its timing includes
the encode commands and excludes the full quality audit. Clip-wide metrics
and weak-range metrics support different choices on this excerpt. The
control receipt is `runs/segment_allocation_2026_11_18/thor/whole_refined/result.json`.

One fresh Qt offscreen run per archive after the encoding and metric jobs
finished submitted **312/312** frames for libaom and **311/312** for the
refined NVENC candidate. The GPU-encoded clip skipped frame 0 at startup.
Both reached the final frame, completed the same three paused seeks and
shut down. Maximum observed seek was 2.26 s for libaom and 0.81 s for the
refined NVENC archive. These single runs used software decoding and measure
Qt submissions and the player clock. They exclude physical presentation
and DAC synchronization. Receipts are `archival_timeline_player_quiet.json`
and `refined_timeline_player_quiet.json` in the respective run folders.
