# From measured prototype to submission: 12 November–12 December 2026

See the [18 November checkpoint](../research/results/NOVEMBER_CHECKPOINT_2026_11_18.md) for the
latest results, supported stream timing and revised delivery dates.

The long-term vision remains much smaller video libraries with faithful,
convenient playback. The December deliverable is a reproducible supported-SDR
archive workflow, a verified player, measured improvements where they survive
fair controls, and a consistent paper/demo/evidence package. Neither universal
70% savings nor subjective equivalence has been established.

## Work started today

- Native 4K two-pass archival AV1 comparison at the fast Thor demo's exact
  complete-byte ceiling: [frozen protocol](../research/protocols/ARCHIVAL_ENCODER_PROTOCOL_2026_11_12.md).
- A reusable independent numerical screen: `scripts/audit_archive.py` and
  `src/hybrid/quality_gate.py`. It checks actual bytes, source identity, native
  geometry/rate, complete-frame audits, supported track/timing layout, exact
  audio, independent RGB reconstruction, pooled RGB PSNR, mean VMAF and its
  fifth percentile. Failed evidence never becomes an approval.
- A single-command native AV1 workflow: `scripts/encode_archive.py`. It copies
  supported audio, fits complete bytes, audits reconstruction and saves a
  decision. It leaves the source intact and the result named `candidate.neura`.
- A desktop/mobile device packet for the user's three Windows laptops, one
  MacBook and two Android phones. Only this Windows machine has local results
  so far; hardware availability is not performance evidence.

Default numerical thresholds are an engineering screen: at most 30% complete
source size, at least 40 dB pooled native RGB PSNR, 95 mean VMAF and 90
fifth-percentile VMAF. They are not a definition of visually lossless video.
Thresholds are recorded, configurable and frozen before evaluating a candidate.
Passing recommends a viewing review; failing recommends keeping the source.

The new screen confirms that the fast Thor demonstration fits the storage,
geometry, integrity, audio and source-free decode requirements but fails the
default quality thresholds. It also exposes the source's 41 ms video/audio
start offset, which the current profile does not explicitly represent. The
new encoder therefore refuses this input rather than silently dropping its
timing semantics. The separate movie experiment remains a frame-index-aligned
coding comparison, not an A/V synchronization validation.

## Delivery checkpoints

| Dates | Concrete output and decision |
| --- | --- |
| 12–14 November | Finish the archival encoder comparison; stabilize the quality-gated CLI; specify and implement original stream-offset preservation with seek tests. |
| 15–18 November | Screen one temporal, source-fitted correction mechanism against a full-budget native AV1 control. Count model/selection bytes and decoding cost. Stop this candidate if it fails the predeclared gate; do not restart the retired 3x3 filter. |
| 19–25 November | Freeze the surviving settings; evaluate additional unused, diverse material; run three fresh repetitions on available desktops. Run Android AV1 compatibility/playback checks separately. Complete blinded viewing checks with recorded consent/conditions and whole-system energy measurements where equipment permits. |
| 26 November–2 December | Integrate retained features, seek/integrity regression checks and clear unsupported-input messages. Prepare the report, slides, final LaTeX revision, reproducible setup instructions and recorded fallback demo. |
| 3–7 December | Guide review, corrections, clean installations on a second Windows laptop and the MacBook, actual cost evidence and institutional plagiarism/permission paperwork. |
| 8 December | Freeze source, artifacts, checksums, measured claims and submission package. |
| 9–11 December | Rehearse; repair submission-blocking defects; recheck the exact submitted build. |
| 12 December | Submit the institution's required deliverables. |

## Research choices

The first CNN, sparse correction and 64-byte linear filter do not earn their
bytes against the tested conventional controls. The next neural candidate
must exploit information the independent-frame filter did not: temporal
redundancy in reconstruction errors, with a small explicitly stored model and
selective application. Motion compensation and temporal restoration are prior
art. A specific implementation still needs a frozen protocol, matched-budget
ablation, independent-source testing and measured decoder cost before any
compression-advantage or novelty claim.

Encoder selection is useful engineering, not a newly invented codec. A
successful archival encode demonstrates a quality/encoding-time tradeoff on
the measured source; it must not be reported as Siren-Zip neural superiority.

Longer-term directions include verified collection-level reuse, portable
hardware decoding, native mobile archive playback and separately validated
HDR/audio profiles. They are research/product milestones beyond the current
SDR implementation, not promised December achievements.

## Run the new workflow

From the repository with its installed dependencies and FFmpeg/libaom:

```powershell
python scripts/encode_archive.py --source "input.mp4" --output-dir "runs/my_archive"
python scripts/audit_archive.py --source "input.mp4" --archive "runs/my_archive/candidate.neura" --output-dir "runs/my_archive_recheck"
```

Use fresh output folders for changed inputs/settings. Exit 0 means a candidate
passed the recorded numerical screen and needs viewing review. Exit 2 means
the numerical/storage screen failed. Exit 1 means unsupported input or an
execution failure. Supported input is explicitly tagged 8-bit limited BT.709
YUV420 CFR, even dimensions through 4096x2160, one video and zero or one
supported copied audio track, zero represented start offsets, no rotated or
non-square-pixel content. Unsupported tracks are not silently discarded.

Institutional remaining evidence is tracked in
[submission requirements](SUBMISSION_REQUIREMENTS_2026_11_12.md). The current
IEEE source/ZIP remains the reviewed visual revision until new results are
complete; do not insert forecast gains into the manuscript.
