# Siren-Zip jury rehearsal

**Vandan Sharma, Aksh Upase, Prathamesh Upase and Om Tundurwar**  
Vishwakarma Institute of Technology, Pune  
Practice package prepared on 18 November 2026. Submission is 12 December.

Use the nine-slide `Siren_Zip_Jury_Defense.pptx` for an approximately eight
minute walkthrough. The presenter notes carry supporting sources. Adjust the
pace and speaker split during rehearsal. The final submission and guide review
remain separate milestones.

| Slide | Time | What to explain |
| --- | ---: | --- |
| 1. Siren-Zip | 0:30 | We built an archive and player and tested whether a learned correction earns its storage. |
| 2. Success criteria | 0:50 | Count every stored byte against the compressed source. Preserve native geometry, timing and audio, then audit picture quality. |
| 3. Prototype | 0:55 | Encode a base, copy supported audio, package the archive, and independently decode and check the result. |
| 4. Thor’s final frame | 0:40 | Point to source on the left and the fast AV1 reconstruction on the right. This is the original movie demonstration, shown at its final frame. |
| 5. Same storage budget | 1:20 | Compare the complete archive sizes and the final 24 frames. Mean VMAF and performance in the hardest part can favor different encodes. |
| 6. Neural experiment | 0:55 | Give the conventional AV1 control the same complete ceiling as the 540p hybrid on the earlier clip. Compare both at the original 4K dimensions. |
| 7. Unused sources | 0:55 | Contrast the similar size ratios of the 720p conversation and 4K60 boxing preview and their very different quality. |
| 8. Playback and seeking | 1:20 | Play a standalone archive, pause, seek and resume. If the player fails, switch to the fallback MP4. |
| 9. Findings | 0:35 | Summarize what was measured, which results fell short and what the next experiment needs to test. |

## Live demo and backup

Use the public Johnny clip for the lowest-risk live run. From the repository
root on the prepared laptop, open the `.neura` archive directly. This clip is
silent. Run the comparison command if the jury wants an original alongside it.

```powershell
python scripts/play_hybrid_mvp.py runs/heldout_2026_11_12/Johnny/20pct/Johnny_av1.neura --device cpu
python scripts/play_hybrid_mvp.py runs/heldout_2026_11_12/Johnny/20pct/Johnny_av1.neura --baseline datasets/heldout_2026_11_12/Johnny_bt709_interpretation.ffv1.mkv --device cpu
```

While the window is open, Space pauses or resumes, Left and Right seek five
seconds, and Escape closes it. Let it reach the final frame, pause or hold
there, then seek back once. Point to the resulting frame. Verify this sequence
on the actual projector computer during rehearsal.

The 18 November local offscreen rehearsal submitted all 601 frames, reached
frame 600, passed the three paused seeks to 300, 600 and 300, and shut down
fully. These are player measurements on the prepared Windows laptop.

The optional movie demonstration requires the user-supplied original clip
for paired playback. The later timing-aware software archive plays on its own.
The slide’s screenshot shows the earlier fast AV1 encode, and slide 5 labels
each later measured variant separately. Use the public test for off-device
sharing.

```powershell
python scripts/play_hybrid_mvp.py runs/archival_encoder_2026_11_12/Thor_archival_libaom_timeline_v5.neura --device cpu
```

If a live run fails, open `Johnny_Fallback_Demo.mp4` beside the slides. It is
a rendered side-by-side comparison of all 601 aligned source and decoded
archive frames, with a two-second final hold. It is silent and uses public
Xiph material. Both 720p inputs are scaled down equally in the side-by-side
display. The fallback demonstrates the reconstructed pictures. Use
slide 8 and the test receipt when discussing seeking or the live interface.

## Short answers for the defense

- **Is the archive lossless?** Decoded audio matches sample for sample in the
  tested audio-bearing cases. Video uses lossy AV1 or the experimental hybrid.
- **Did the team meet the 30% goal?** We met the storage ceiling on selected
  inputs. The tested Thor variants fell below the project’s absolute quality
  thresholds. The 4K60 boxing case illustrates that size alone is insufficient.
- **Why show the neural method if AV1 won?** The fair comparison charged the
  correction bytes to the archive. It shows where the tested approach falls
  short and provides a stronger baseline for a future correction.
- **What does VMAF establish?** It is an objective predictor. Report whole-clip
  quality and the weaker frames, and use a controlled viewing test to support
  a claim of source-equivalent quality.
- **Does the 4K result establish real-time playback on all devices?** The quiet
  Windows offscreen run submitted 312/312 frames for the software archive and
  completed three seeks. The refined GPU-encoded archive submitted 311/312.
  Other devices and physical display/audio timing still need measurements.
- **How does this relate to SDG 12?** The form maps the work to Sustainable
  Consumption. We measured storage. Whole-system energy and training energy
  are still needed to assess the resource tradeoff.

## Before the release freeze

- Rehearse the live and backup demos on the jury machine. Open the MP4 locally
  in airplane mode or on a machine without internet service.
- Collect the device test receipts and viewing evidence. Use the existing
  [device test instructions](../project/DEVICE_TEST_PACKET_2026_11_12.md) with the local team packet.
- Gather actual quotes or bills, whole-system and training energy, the
  institutional plagiarism report, applicable permissions, and guide sign-off.
- Reconcile the final paper, report, deck and form against the same measurements
  before the 8 December freeze. Keep the current technical disclosure review
  distinct from the course demo.

See the [matched-size 4K report](../research/results/ARCHIVAL_ENCODER_RESULTS_2026_11_18.md),
[unused-source results](../research/results/SEGMENT_ALLOCATION_RESULTS_2026_11_18.md),
[Overleaf source and build guide](../siren_zip_paper/README.md) and
[institutional checklist](../project/SUBMISSION_REQUIREMENTS_2026_11_12.md).
