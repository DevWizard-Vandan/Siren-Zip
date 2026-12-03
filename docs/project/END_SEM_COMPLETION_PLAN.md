# End-sem completion plan — 12 December 2026

Updated 12 November 2026. The user confirmed submission on **12 December 2026**.
Target a release freeze by 8 December and complete rehearsals by 11 December.
The current execution schedule and measurement results are in the
[18 November checkpoint](../research/results/NOVEMBER_CHECKPOINT_2026_11_18.md).
The IEEE-style paper must be 7–8 pages **including references**. The
institution's exact submission rubric remains to be confirmed with the supervisor.

## Scope and present evidence

Deliver a reproducible SDR hybrid video-archival prototype, a measured
evaluation, a polished demonstration, an eight-page research paper, and a
technical invention disclosure/patent working draft. Publication acceptance,
patentability and the original universal high-fidelity compression goal are
not established by completing these deliverables.

Present archive: `shangchi_13s_hybrid_mvp.neura`, 2,272,045 bytes / 8,170,505
source bytes = 27.81%. Video is reconstructed at 960×540, 332 frames at
24000/1001 fps; it is not source-resolution 4K reconstruction. The first
stereo Opus track is copied, and decoded float32 samples match the source.
The 540p base scores 41.355 dB global RGB PSNR; the gated correction scores
41.608 dB. Native-size comparisons after upscaling score 40.575 and 40.636 dB.
The learned correction therefore contributes 0.253 dB at 540p and 0.061 dB at
native size. Sequential hybrid decoding averages 37.67 frames/s on an RTX
4050 Laptop GPU and 4.16 frames/s on the tested CPU configuration, excluding
audio, GUI and presentation.

Encoding, archive integrity, model loading, complete decoding, audio equality,
and offscreen viewing/pause/seek have been checked. User-confirmed desktop
playback and side-by-side comparison work. The measured source and result
hashes are recorded in `runs/hybrid_mvp_report.json`.

## Priority 1 — establish whether the neural layer is useful

**Initial checkpoint completed October 2:** all 332 frames of the current clip
were compared at the same complete byte ceiling against H.264, HEVC and AV1.
The hybrid loses in global native RGB PSNR to all three. A native-resolution
gate ablation improves it slightly but does not reverse that result. The
[matched-size report](../research/results/MATCHED_SIZE_RESULTS.md) documents the evidence. Multiple
clips, resolutions and rate points remain outstanding.

**Further October 2 checkpoint:** 1080p controls and a selective DCT residual
prototype are complete. The residual loses slightly to spending its bytes on
540p AV1 alone, and 1080p AV1 is strongest on the current clip. Average sparse
CPU throughput is above 60 fps but p95 exceeds the frame-time budget and
presentation is excluded. See [the full report](../research/results/RESOLUTION_AND_SPARSE_RESULTS.md).
Three short public development excerpts are downloaded with verified lossless
sample preservation; the [dataset protocol](../research/protocols/PUBLIC_BENCHMARK_PROTOCOL.md)
separates raw-source codec evaluation from compressed-source storage savings.
Multiple evaluated clips and rate points remain outstanding.

**Dataset checkpoint completed October 2:** the seven supplied clips are
inventoried with acquisition provenance and content notes. Five supported SDR
sources have full-frame H.264/AV1 references below 30%, with exact AAC samples
and VMAF/float-SSIM measurements. HLG is retained as unsupported; the screen
clip fails the copied-audio budget. Three public silent excerpts also have
video-only development controls. See [dataset evidence](../research/results/DATASET_RESULTS_2026_10_02.md).
Actual proposed-method tests on these sources, several rate points, native
resolution choices and held-out evaluation remain outstanding.

**Native component checkpoint completed October 2:** all five supported SDR
sources now have native 1080p full-budget AV1 and charged spatial correction
archives. Every frame and exact AAC samples were audited. The fixed 3% DCT
allocation loses in PSNR, VMAF and float SSIM on all five; it should not be
promoted as the principal contribution. Native AV1 improves RGB PSNR by
1.92–5.51 dB over the enlarged 540p references. Timings were refreshed after
encoding/metric jobs; a separate pixel-identical PyAV decoder test speeds up
the native faces clip by about 2.5×, excluding presentation. See
[native results](../research/results/NATIVE_CORRECTION_RESULTS_2026_10_02.md).

The [October 2 prior-art update](../research/PRIOR_ART_UPDATE_2026_10_02.md) includes
S-NVRC, NVRC-Lite, NVRC++ and CVPR 2025 neural wrappers. Generic bit/compute
scalability or base/enhancement coding cannot serve as our novelty claim.
Multiple rates, stronger neural baselines, one distinct advantageous mechanism,
held-out evaluation and true color-managed profiles remain outstanding.

**Color decoding checkpoint completed October 2:** a version-3 SDR BT.709
contract is implemented for new references, with explicit matrix/range and
per-frame tag validation. Zero-record native AV1 controls were migrated with
identical compressed payloads; all 3,990 source/base frame conversions match
independent FFmpeg samples, and exact AAC plus the complete 30% ceilings are
retained. All five have new full-frame native RGB and VMAF/float-SSIM audits.
Twenty-seven focused tests and new/legacy offscreen viewer checks passed.
Legacy models/corrections retain their original contract and need fresh
fitting for BT.709 RGB. This is a decoding correction, not compression gain;
display ICC/transfer conversion and HDR remain future work. See
[color handling results](../research/results/COLOR_HANDLING_RESULTS_2026_10_02.md). Strong neural
reproduction, several rates and held-out tests remain the next research work.

**October 11 baseline milestone completed:** the October 9 study resumed after
interruption with completed-point hashes verified and partial outputs retained.
All 56 requested native AV1/HEVC cases at 15%, 20%, 25% and 30% are recorded:
37 successful points, 10 copied-audio-infeasible points, eight unsupported HDR
points and one HEVC two-pass fitting failure. The successful controls have
14,835 full-frame RGB/perceptual comparisons and identical copied AAC. AV1
scores higher than HEVC in PSNR/VMAF/float SSIM on all 18 successful paired
points. Actual rates differ; no exact matched-rate or BD-rate claim is made.
See [rate results](../research/results/RATE_SWEEP_RESULTS_2026_10_09.md).

An established DCVC-RT baseline now has 20 actual-stream QP points on the five
eligible clips and 7,980 independently audited native reconstructions. Its
provided model files total 265,663,315 bytes; standalone and shared-model
accounting are explicit, separate from coding-payload curves. A source-free
360-frame decode exactly matches its earlier reconstructed YUV hash. The
runtime is an adapted local PyTorch fallback, not a published fused-kernel
speed reproduction. Thirty-two relevant foundation tests plus three recovery
tests passed, along with HEVC offscreen paired seeking. A separate constant-QP
diagnostic can fit the dark clip's 20% ceiling but has poor measured quality;
it does not replace the frozen failed fitting point. See
[neural results](../research/results/NEURAL_BASELINE_RESULTS_2026_10_09.md) and
[frozen neural protocol](../research/protocols/DCVC_BASELINE_PROTOCOL_2026_10_09.md).

**12 November focused experiment completed:** a 64-byte quantized clip-fitted
RGB postfilter was screened on all five native SDR 20% AV1 references. The
charged archives add 433–449 bytes and retain exact audio, with all 1,995
candidate frames independently audited and reproduced without the source.
PSNR gains are only 0.002–0.022 dB; VMAF falls on four clips and added p95
software decoding time is 84–136 ms. The frozen quality, perceptual and cost
criteria fail. Retire this configuration. Thirty-nine relevant tests and an
offscreen stored-archive paired playback/seek check passed. See
[filter results](../research/results/FITTED_FILTER_RESULTS_2026_11_12.md) and the
[frozen protocol](../research/protocols/FITTED_FILTER_PROTOCOL_2026_11_12.md).

**12 November validation and player checkpoint:** four native AV1 rate points
on two previously unused 720p60 VP9 conversation sources now have 2,404 audited
frames, source-free hashes and original compressed-size denominators. Their
missing color tags require an explicitly documented BT.709 interpretation.
See [unused-source results](../research/results/HELDOUT_RESULTS_2026_11_12.md).

Five complete Qt player cases measured startup, frame submissions, memory,
application-clock offsets and three paused seeks each. The scheduling revision
raises native faces submissions from 299/360 to 359/360, both silent 60 fps
clips to 600/601, and the CUDA hybrid from 275/332 to 332/332 in its final run.
CPU neural playback remains limited at 106/332. Offscreen presentation excludes monitor
refresh and hardware audio latency. All seeks and shutdown checks passed.
See [player results](../research/results/PLAYER_SESSION_RESULTS_2026_11_12.md).

The Overleaf-ready IEEE-style source is in `docs/siren_zip_paper/main.tex`,
with the four confirmed authors, VIT affiliation and the measured results.
Its local validation compile produces eight pages including references.

The subsequent IEEE formatting revision follows the user's pasted sample,
with four individual author/email blocks, the Keywords label, IEEEtran BibTeX
references, compact vector figures and balanced final columns. Its revised
validation compile also produces eight pages.

The visual revision adds two actual Windows player screenshots, a complete
archive-byte breakdown and a measured playback-submission chart. The paper now
has seven figures across eight pages, including references. Screenshot and
chart provenance is packaged in `data/visual_evidence.json` with the Overleaf
source. The screenshots illustrate the conventional reference playback paths;
the numerical claims retain their recorded measurement scope.

Next: align the report/slides/demo, and close the institutional evidence
items in [submission requirements](SUBMISSION_REQUIREMENTS_2026_11_12.md).
The measured prototype and failed correction experiments provide the current
paper evidence. A Siren-Zip advantage, subjective equivalence, display
management, neural-method generalization and publication/patent novelty remain
unproven.

The existing same-base comparison is an ablation. It does not show that a
hybrid is more efficient than conventional video at the same total size.

For each evaluated source, compare:

1. Previous neural-only representation where available.
2. Base-only `.neura`, with no model payload, at matched total archive bytes.
3. Same base with neural enhancement always enabled.
4. Same base with current per-frame quality gate.
5. Conventional H.264, HEVC and AV1 controls at matched whole-file bytes.
6. A clearly specified proposed improvement, if implemented.

Audio, model, gate, container, indexes and any shared/external dependencies all
count toward storage. Give the conventional control the bytes that the hybrid
spends on its model. Compare reconstructed frames at the same native source
resolution and source frame indices, using documented scaling and color
conversions. Also report working-resolution scores as a separate diagnostic.

Use several achieved sizes around 15%, 20%, 25% and 30% of each already-
compressed source, when achievable. Record failures rather than discarding
them. Plot native quality versus **actual complete bytes**, not only requested
bitrates. Compute BD-rate only if curves have a useful overlapping quality
range; do not extrapolate across disjoint ranges.

Decision: retain neural correction as an advantageous component only where
its quality gain justifies both its complete byte cost and decoder cost.
If it loses, present that result and investigate a cheaper or selective layer.

## Priority 2 — broaden and standardize the evaluation

Aim for 8–12 short clips for the course submission, with a 5–6-clip minimum
if the deadline is early. Cover faces, fast motion, dark scenes, fine textures,
animation, text/screen content, camera motion and scene cuts. Use public
benchmarks and recordings with appropriate permission. Keep the current film
excerpt as a local demo rather than redistributing it as a research dataset.

UVG provides public 4K test sequences: https://ultravideo.fi/dataset.html .
Its raw sequences do not define an already-compressed source-size denominator;
if preparing encoded sources, freeze and report that encoding recipe before
testing `.neura`. Do not inflate reference sizes to make the target easier.
Audio-free benchmark sequences need an explicitly documented video-only
evaluation path; the current encoder requires stereo Opus. Keep genuine
audio-preservation tests separate from artificially added silent tracks.

Use development clips for choosing architecture/settings, then freeze those
choices before evaluating further clips. A clip-specific codec legitimately
fits each source at encoding time; the stored fitted weights still count.
That differs from training one shared model on the evaluation set without
declaring it. Repeat representative neural fits with multiple seeds and report
variation, or explicitly state the single-seed limitation.

Store source manifests, hashes, provenance/permissions, frame counts, timing,
source codec/settings, model settings, tool versions and outputs as CSV/JSON.

## Priority 3 — test one focused technical contribution

The 12 November fitted-filter candidate has completed its frozen screen and
was retired. Earlier candidate ideas include native-quality and hardware-aware
allocation between base bitrate, small neural corrections and selectively
stored spatial residuals. These remain exploratory and need their own study.

The allocator should make concrete choices under both a total byte budget and
a measured decode-time budget. Its target must be native-resolution error,
with an explicitly defined temporal-consistency penalty if one is used.
Model descriptions, selection bits and residuals must all be charged.

Start with feasible variants: native-resolution gate selection; cheaper
8/16-channel models; scene/region selection; selective residual coding.
Do not add every variant. Select one mechanism, specify it in pseudocode,
implement it, and compare it with simpler alternatives.

Ablate each actual component: no neural layer, no selection, no cost constraint,
no residual layer, and the complete method. Measure storage, quality and cost.
Demonstrating improvement from an added component is not sufficient if the
extra bits could have improved the conventional base more.

This is a research hypothesis, not a novelty determination. Neural wrappers,
enhancement layers, rate–distortion optimization, conditional execution and
residual coding already exist. Search the closest papers and patent claims
before asserting that the precise mechanism is new.

## Priority 4 — finish the engineering demonstration

- Validate encoding on all supported clip types and reject unsupported inputs
  clearly; add a video-only path for audio-free test sequences if needed.
- Specify the hybrid format separately from NEU2, including model architecture,
  tensor encoding, selection bits, integrity fields and compatibility rules.
- Measure actual presentation/drop counts, A/V timing estimates and seek time.
  An audio media-player position is not a measured hardware-DAC clock.
- Measure cold-start time, peak process RAM/VRAM, full-clip runtime, encode time
  and at least two named hardware configurations where available.
- Preserve the comparison viewer; improve basic timeline/position labels,
  loading/failure feedback and a visible quality/performance mode indicator.
- Confirm portable setup with pinned dependencies and explicit FFmpeg needs.
- Test missing inputs, malformed archives, early media EOF, seeking, cleanup
  and playback without the original source present.
- Freeze a reproducible release/commit, commands, benchmark outputs and a
  short recorded fallback demonstration. Verify media/dependency licenses.

Do not make the semester completion contingent on 8K, Dolby Vision, Atmos,
DTS:X, arbitrary VFR, lossless restoration of any input, or CPU/mobile 4K60.
Keep these as future work until implemented and individually validated.

## Metrics and figures

Minimum results: complete bytes and source-size ratio; native RGB or luma PSNR
with its exact definition; SSIM/MS-SSIM; appropriately configured SDR VMAF;
worst-frame/scene results; decoded-audio identity; encode time; decoder
p50/p95; actual playback drops; seek latency; RAM/VRAM. Include a small blinded
paired viewing exercise if practical, documenting participants, setup and its
limited statistical power. Do not infer perceptual indistinguishability from
a PSNR threshold alone.

Paper figures: architecture, encoding/selection flow, native rate–quality
curves, quality–decode-cost trade-off, and representative crops/failure cases.
Tables: overall per-clip results, byte breakdown, ablations and hardware.
Use reproducible plots from saved results rather than manually entered values.

## Eight-page IEEE-style paper

Working title: **Siren-Zip: Evaluating a Self-Contained Hybrid Neural Video
Archive under a Storage Budget**. If a new allocator earns demonstrated gains,
revise the title and contribution statement to name that mechanism precisely.

| Material | Approximate pages |
| --- | ---: |
| Abstract and introduction | 1.00 |
| Related work and identified gap | 0.75 |
| Architecture, algorithm and format | 1.75 |
| Experimental protocol | 1.00 |
| Results, ablations and figures | 1.75 |
| Limitations and discussion | 0.50 |
| Conclusion | 0.25 |
| References | 1.00 |
| **Total** | **8.00** |

Use the official IEEE template appropriate to the eventual venue:
https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/ .
An IEEE-style course paper is not an accepted IEEE publication; verify the
chosen venue's page limits and current indexing separately before submission.

Rewrite `docs/IEEE_RESEARCH_PAPER.md`; its historical results and architecture
claims do not describe the current hybrid implementation. Confirm actual
authors, affiliations and contributions; do not inherit invented names.
The paper source should contain verified references and measured numbers only.
Preserve `.tex` and a compiled, visually checked PDF. For a standalone `.tex`
artifact use the Codex built-in source editor/compiler, embedding required
figures where necessary; a venue source package can be prepared later.

## Patent working draft

Replace the historical `docs/PATENT_DISCLOSURE.md` with a disclosure tied to
the actual candidate mechanism. Do not carry forward unsupported continuous
spatial-field, zero-drift, unlimited-detail, HDR or performance assertions.

Contents: technical problem, closest prior art, precise distinguishing feature,
system and flow drawings, reproducible embodiments, variants, measured technical
effect, candidate independent/dependent claim concepts, and a novelty/claim-
feature comparison matrix. Separate implemented embodiments from proposed ones.

Search academic work plus patent publications, including neural enhancement,
base/enhancement layers, adaptive filters, region residuals, rate–distortion–
complexity allocation and conditional decoding. Match claim features rather
than relying only on similar titles.

Confirm actual inventors, applicant/ownership, university policy and intended
jurisdiction. Novelty, inventive step, industrial application and statutory
exclusions need review; better quality alone does not establish patentability.
For an Indian filing, Section 3(k) makes algorithm/computer-program eligibility
a material issue. A technical systems claim also needs substance and novelty.

Primary references:
- https://ipindia.gov.in/basics-of-patents
- https://ipindia.gov.in/acts/patent-act-1970/section-3
- https://www.wipo.int/edocs/pubdocs/en/wipo-pub-867-23-en-wipo-patent-drafting-manual.pdf

Have the institution's IP cell or a patent professional review the draft.
Record prior public disclosures, including repository contents and demos,
before deciding filing/publication order. Public disclosure can affect novelty;
do not assume a grace period or describe a draft as filed/patent pending.

## Delivery schedule from 12 November

| Period | Required output |
| --- | --- |
| Completed 11 October | Conventional multi-rate controls and DCVC-RT reproduction with failures and dependency costs |
| 12–18 November | Freeze and test one focused mechanism; decide whether its gains justify retaining it |
| 19–25 November | Unused clips, final component comparisons, viewing checks and complete-player instrumentation |
| 26 November–2 December | Rewrite/compile eight-page paper; technical patent draft; report, slides and demo |
| 3–7 December | Supervisor/IP review, corrections, clean setup verification and recorded fallback demo |
| 8–11 December | Freeze reproducible submission package and rehearse |
| 12 December | Submit institution-specific deliverables |

If the new component shows no repeatable advantage, retain the honest measured
comparison as the course project and narrow publication/patent ambitions. Do
not create unsupported claims to meet the calendar.

## Definition of done

The project is ready for the course submission when a clean setup can encode
and play supported material; several clips have reproducible, fairly matched
comparisons; complete size and native quality/cost are reported; failure cases
and unsupported formats are clear; and the demo, eight-page PDF/LaTeX source,
report and reviewed technical patent draft agree with the implementation.

A publication submission additionally needs a defensible contribution,
sufficient evidence for that claim and compliance with the selected venue.
A patent filing additionally needs a reviewed enabling specification,
claim-level prior-art analysis, eligibility assessment and confirmed ownership.
