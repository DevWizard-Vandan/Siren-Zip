# SIREN-VLC demonstration guide

**Plan for an eight-minute walkthrough.** Use a prepared comparison, one measured result, and a short explanation of what the project still needs to establish.

[Demo file locations](project/DEMO_MEDIA.md) · [Detailed jury runbook](jury_2026_11_18/JURY_RUNBOOK.md) · [Measured results](research/results/MATCHED_AV1_RESULTS_2026_11_30.md)

## Before the presentation

Double-click Open-Siren-Zip.cmd and confirm the default pair opens. Seek to a busy shot and verify both panes, then pause at the start. Rehearse **F11**, **1**, **2**, **3**, and **Esc** on the display you will use. If the trailer is unavailable, choose a prepared available pair from the comparison library.

## Run of show

| Time | Show | Explain |
| --- | --- | --- |
| 0:00–1:00 | Source and archive file sizes | The project tests whether high-resolution video can occupy less archival storage while remaining practical to retrieve and inspect. |
| 1:00–2:00 | One .neura file opened on its own | The prototype packages a video representation, supported audio, and timing information. It stores all of the bytes counted for this comparison. |
| 2:00–4:00 | Paired playback, seeking, and fullscreen | Play both views, pause on detail, and switch between panes at the same timestamp. Show the shared seek bar and audio controls. |
| 4:00–5:00 | Comparison dashboard | Point out the declared FPS, measured paint FPS, and timestamp drift. Export a session report if time permits. |
| 5:00–6:00 | Export dialog | Show output path, encoder choice, and progress. Use a short input or a prepared export to keep the demo on schedule. |
| 6:00–8:00 | Research results | Present Vidyo4 and Boxing at about 30% of source bytes. Vidyo4 passed the numerical picture screen, Boxing fell short, and controlled viewing remains open. |

## Questions to be ready for

**Why can two clips save the same space and look different?** The byte budget gives the encoder a constraint. Motion, texture, and scene changes determine how difficult it is to preserve the picture within that budget.

**Did the neural correction beat conventional AV1?** In the matched-size Shang-Chi comparison, AV1 measured 42.29 dB native RGB PSNR and the hybrid measured 40.64 dB. The experiment establishes a fair baseline for future corrections. [Matched-size report](research/results/MATCHED_SIZE_RESULTS.md)

**Is the trailer proof of archival quality?** The trailer demonstrates playback and a measured size reduction. The project uses separate frame-aligned quality measurements and controlled viewing to evaluate archival fidelity.

**Why might a terminal encode finish sooner?** Compare the encoder, preset, source interval, and output constraints. The UI export includes packaging and verification as well as encoding, so compare total times for the same complete workflow.

[Back to the documentation index](README.md)
