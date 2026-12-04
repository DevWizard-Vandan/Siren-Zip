<div align="center">

# Siren-Zip Documentation Hub

*Specifications, evaluation protocols, measured benchmarks, and manuscript sources for `.neura` video archiving and SIREN-VLC.*

[Project Overview](../README.md) &middot;
[Demo Media](project/DEMO_MEDIA.md) &middot;
[Presentation Guide](PRESENTATION_SCRIPT.md) &middot;
[Manuscript Workspace](siren_zip_paper/README.md)

</div>

---

## Start Here by Goal

| If you want to&hellip; | Read this first |
| :--- | :--- |
| **Launch &amp; demonstrate SIREN-VLC** | [Demo Media &amp; Outputs](project/DEMO_MEDIA.md) &rarr; [Presentation Guide](PRESENTATION_SCRIPT.md) |
| **Browse the CLI &amp; `scripts/` tools** | [Scripts Directory Guide](../scripts/README.md) &rarr; [CLI Entrypoint](../src/cli.py) |
| **Understand the `.neura` contracts** | [Cold-Storage Acceptance Criteria](architecture/COLD_STORAGE_CRITERIA.md) &rarr; [Experimental Profiles](architecture/EXPERIMENTAL_PROFILES.md) |
| **Inspect the hybrid CNN prototype** | [Hybrid MVP Architecture](architecture/HYBRID_MVP.md) &rarr; [Matched-Size Comparison](research/results/MATCHED_SIZE_RESULTS.md) |
| **Review jury &amp; paper materials** | [Jury Runbook](jury_2026_11_18/JURY_RUNBOOK.md) &rarr; [Technical Brief](jury_2026_11_18/TECHNICAL_BRIEF.md) &rarr; [LaTeX Manuscript](siren_zip_paper/README.md) |

---

## Architecture &amp; Specifications

> [!NOTE]
> Every archival claim in Siren-Zip distinguishes between **numerical screening** (byte ratio, native RGB PSNR, VMAF, PCM audio hash) and **controlled visual equivalence**. Neither metric thresholds nor ZIP framing imply a general neural compression advantage on their own.

| Specification | Scope |
| :--- | :--- |
| [Cold-Storage Acceptance Criteria](architecture/COLD_STORAGE_CRITERIA.md) | The 30% whole-file byte gate, native-resolution scoring, exact audio sample checks, and cold-storage reliability rules |
| [Experimental Profiles](architecture/EXPERIMENTAL_PROFILES.md) | Binary vs. ZIP container layouts, `SPR1` Zstd DCT residual format, `BT.709` vs. compatibility RGB matrices, and current bounds |
| [Hybrid MVP](architecture/HYBRID_MVP.md) | Reproducing the H.264 base + `ResidualEnhancer` NPZ + frame-gate pipeline |

---

## Research Protocols &amp; Measured Findings

```mermaid
flowchart LR
    P["Frozen Protocol"] --> E["Controlled Run (runs/)"]
    E --> A["Independent Decode & Audit"]
    A --> G["Numerical Screen & Evidence JSON"]
    G --> R["Published Result Report"]
```

| Study Area | Method &amp; Protocol | Measured Results |
| :--- | :--- | :--- |
| **Archival encoder (4K &amp; AV1)** | [Frozen protocol](research/protocols/ARCHIVAL_ENCODER_PROTOCOL_2026_11_12.md) | [November matched-size 4K results](research/results/ARCHIVAL_ENCODER_RESULTS_2026_11_18.md) &middot; [30 Nov AV1 follow-up](research/results/MATCHED_AV1_RESULTS_2026_11_30.md) |
| **Content-adaptive AV1** | [Burst protocol](research/protocols/AV1_BURST_PROTOCOL_2026_11_18.md) &middot; [Segment allocation](research/protocols/SEGMENT_ALLOCATION_PROTOCOL_2026_11_18.md) | [Burst replication](research/results/AV1_BURST_REPLICATION_2026_11_18.md) &middot; [Allocation results](research/results/SEGMENT_ALLOCATION_RESULTS_2026_11_18.md) |
| **Quality-first search** | [Search protocol](research/protocols/QUALITY_FIRST_PROTOCOL_2026_11_18.md) | [Picture-quality results](research/results/QUALITY_FIRST_RESULTS_2026_11_18.md) &middot; [Storage comparison](research/results/STORAGE_COMPARISON_2026_11_18.md) |
| **Conventional rate sweep** | [Rate sweep protocol](research/protocols/RATE_SWEEP_PROTOCOL_2026_10_09.md) | [Multi-budget results](research/results/RATE_SWEEP_RESULTS_2026_10_09.md) |
| **Established neural codec (DCVC)** | [DCVC baseline protocol](research/protocols/DCVC_BASELINE_PROTOCOL_2026_10_09.md) | [DCVC results &amp; model-byte accounting](research/results/NEURAL_BASELINE_RESULTS_2026_10_09.md) |
| **Native-resolution correction** | [Native correction protocol](research/protocols/NATIVE_CORRECTION_PROTOCOL.md) | [Native correction results](research/results/NATIVE_CORRECTION_RESULTS_2026_10_02.md) &middot; [Resolution studies](research/results/RESOLUTION_AND_SPARSE_RESULTS.md) |
| **Learned RGB filter** | [Fitted filter protocol](research/protocols/FITTED_FILTER_PROTOCOL_2026_11_12.md) | [Quality &amp; decoding cost](research/results/FITTED_FILTER_RESULTS_2026_11_12.md) |
| **Public &amp; held-out benchmarks** | [Acquisition &amp; prep](research/protocols/PUBLIC_BENCHMARK_PROTOCOL.md) &middot; [Held-out protocol](research/protocols/HELDOUT_PROTOCOL_2026_11_12.md) | [Seven-clip evaluation](research/results/DATASET_RESULTS_2026_10_02.md) &middot; [Held-out results](research/results/HELDOUT_RESULTS_2026_11_12.md) &middot; [Color handling](research/results/COLOR_HANDLING_RESULTS_2026_10_02.md) |
| **Shang-Chi development clip** | [Hybrid MVP method](architecture/HYBRID_MVP.md) | [Initial quality results](research/results/QUALITY_RESULTS.md) &middot; [Same-size codec comparison](research/results/MATCHED_SIZE_RESULTS.md) |
| **Player session telemetry** | [Measurement protocol](research/protocols/PLAYER_SESSION_PROTOCOL_2026_11_12.md) | [Session measurements](research/results/PLAYER_SESSION_RESULTS_2026_11_12.md) &middot; [Thor movie demonstration](research/results/MOVIE_DEMO_RESULTS_2026_11_12.md) |

Supporting strategy, prior art, raw evidence JSONs, and plots live in [Research Strategy](research/RESEARCH_STRATEGY_2026.md), [Prior-Art Update](research/PRIOR_ART_UPDATE_2026_10_02.md), [evidence/](research/evidence/), and [figures/](figures/).

---

## Manuscript, Jury &amp; Project Records

| Record | Contents |
| :--- | :--- |
| [IEEE-Style LaTeX Project](siren_zip_paper/README.md) | Manuscript source, bibliography, generated tables, and build notes |
| [Jury Runbook](jury_2026_11_18/JURY_RUNBOOK.md) &amp; [Technical Brief](jury_2026_11_18/TECHNICAL_BRIEF.md) | Rehearsal checklist, fallback clips, and defense notes |
| [November Research Checkpoint](research/results/NOVEMBER_CHECKPOINT_2026_11_18.md) | Consolidated scope and measured checkpoint as of 18 November |
| [November Sprint](project/NOVEMBER_SPRINT_2026_11_12.md) &amp; [End-Semester Plan](project/END_SEM_COMPLETION_PLAN.md) | Dated milestones, completed deliverables, and open items |
| [Submission Requirements](project/SUBMISSION_REQUIREMENTS_2026_11_12.md) &amp; [Resource Runbook](project/EDI_RESOURCE_MEASUREMENT_RUNBOOK.md) | Institutional deliverables and GPU/CPU measurement procedures |
| [Device Test Packet Guide](project/DEVICE_TEST_PACKET_2026_11_12.md) | Rehearsal setup and cross-device verification logs |
| [Early Research Draft](IEEE_RESEARCH_PAPER.md) &amp; [Technical Disclosure](PATENT_DISCLOSURE.md) | Historical hypotheses and draft claims retained for project provenance |
