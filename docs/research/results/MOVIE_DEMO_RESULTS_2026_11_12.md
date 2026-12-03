# Thor movie demonstration — 12 November 2026

The demonstration uses the supplied Thor Arrives In Wakanda.mp4 excerpt in the local Downloads folder. It is an excerpt of Thor's arrival
in Wakanda from *Avengers: Infinity War* (Marvel Studios, 2018). Credit identifies
the film; the excerpt is not a public-domain benchmark or a project-owned film.

This is a separate demonstration of the existing native AV1 reference archive
and comparison player. It has zero neural correction records and does not alter
the frozen multi-rate, DCVC, unused-source or complete-player studies.

| Property | Measured result |
| --- | --- |
| Original compressed file | 30,144,476 bytes |
| Complete `.neura` archive | 7,672,974 bytes |
| Archive / original file | 25.453997% |
| Resolution | Native 3840 x 2160 |
| Video | 312 frames at 24000/1001 fps; 13.013 s |
| Color | Tagged limited-range 8-bit YUV420 BT.709 SDR |
| Encoder | NVIDIA NVENC AV1, p7 HQ VBR, 4 Mb/s requested, 4.5 Mb/s maximum |
| Global native RGB PSNR | 39.940215 dB |
| Mean reconstructed VMAF | 89.899081 |
| Mean float SSIM | 0.992519891 |
| Audio | Original stereo 48 kHz AAC copied; decoded float32 samples identical |
| Decoded audio byte count | 4,997,120 |
| Independent source-free decode | Matches the perceptual audit's complete RGB SHA-256 |

The first 5 Mb/s encoding exceeded the complete 30% ceiling and was rejected.
Its files, commands and rejection receipt are retained; the selected 4 Mb/s
encoding fits. Both are local to `runs/movie_demo_2026_11_12/`. The final report,
per-frame RGB audit, every-frame VMAF/SSIM log, source and archive hashes, encoding
commands and runner are saved there. An audited summary is packaged with the
Overleaf source in `data/movie_demo_summary.json`.

The paper's Figure 2 is an actual native Windows comparison-player capture,
with the original on the left and the reconstructed archive on the right.
The user requested the clip's final frame, replacing the earlier Thor close-up.
The player held the final frame after playback and its audio tail ended naturally.
No seeking was used for the replacement capture. The JPEG is unchanged
from the native capture, and its hash is recorded in `data/visual_evidence.json`.
The earlier Johnny comparison image is preserved in the pre-revision paper
backup; the public KristenAndSara standalone screenshot remains in Figure 6.

These numerical results describe this source and encoder configuration.
The demonstration does not establish subjective transparency, a neural coding
gain, physical monitor throughput, or hardware audio/video synchronization.
The source clip and generated movie archive are omitted from the Overleaf ZIP.
