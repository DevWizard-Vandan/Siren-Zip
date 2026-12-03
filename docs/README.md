# Siren-Zip documentation

[Project overview](../README.md) · [Run the demo](PRESENTATION_SCRIPT.md) · [Open the manuscript](siren_zip_paper/README.md)

## Player and archive

| Guide | Use it to |
| --- | --- |
| [Demo media and outputs](project/DEMO_MEDIA.md) | Locate the default trailer and the other built-in comparisons |
| [Cold-storage acceptance criteria](architecture/COLD_STORAGE_CRITERIA.md) | Apply the byte, quality, recovery, and viewing requirements |
| [Experimental profiles](architecture/EXPERIMENTAL_PROFILES.md) | Identify decoder, audio, and color handling by profile |
| [Hybrid MVP](architecture/HYBRID_MVP.md) | Reproduce the conventional base plus learned-correction prototype |
| [Presentation guide](PRESENTATION_SCRIPT.md) | Rehearse an eight-minute player demonstration |
| [Jury runbook](jury_2026_11_18/JURY_RUNBOOK.md) and [technical brief](jury_2026_11_18/TECHNICAL_BRIEF.md) | Reuse the recorded November rehearsal and defense notes |

## Research protocols and results

| Study | Method | Findings |
| --- | --- | --- |
| Archival encoder | [Frozen protocol](research/protocols/ARCHIVAL_ENCODER_PROTOCOL_2026_11_12.md) | [November matched-size 4K results](research/results/ARCHIVAL_ENCODER_RESULTS_2026_11_18.md) and [30 November AV1 follow-up](research/results/MATCHED_AV1_RESULTS_2026_11_30.md) |
| Content-adaptive AV1 | [Burst protocol](research/protocols/AV1_BURST_PROTOCOL_2026_11_18.md) and [segment allocation](research/protocols/SEGMENT_ALLOCATION_PROTOCOL_2026_11_18.md) | [Burst replication](research/results/AV1_BURST_REPLICATION_2026_11_18.md) and [allocation results](research/results/SEGMENT_ALLOCATION_RESULTS_2026_11_18.md) |
| Quality-first search | [Search protocol](research/protocols/QUALITY_FIRST_PROTOCOL_2026_11_18.md) | [Picture-quality results](research/results/QUALITY_FIRST_RESULTS_2026_11_18.md) and [storage comparison](research/results/STORAGE_COMPARISON_2026_11_18.md) |
| Conventional rate sweep | [Rate sweep protocol](research/protocols/RATE_SWEEP_PROTOCOL_2026_10_09.md) | [Multi-budget results](research/results/RATE_SWEEP_RESULTS_2026_10_09.md) |
| Established neural codec | [DCVC baseline protocol](research/protocols/DCVC_BASELINE_PROTOCOL_2026_10_09.md) | [DCVC results and model-byte accounting](research/results/NEURAL_BASELINE_RESULTS_2026_10_09.md) |
| Native-resolution correction | [Native correction protocol](research/protocols/NATIVE_CORRECTION_PROTOCOL.md) | [Native correction results](research/results/NATIVE_CORRECTION_RESULTS_2026_10_02.md) and [resolution studies](research/results/RESOLUTION_AND_SPARSE_RESULTS.md) |
| Learned RGB filter | [Fitted filter protocol](research/protocols/FITTED_FILTER_PROTOCOL_2026_11_12.md) | [Quality and decoding cost](research/results/FITTED_FILTER_RESULTS_2026_11_12.md) |
| Public and held-out material | [Acquisition and preparation](research/protocols/PUBLIC_BENCHMARK_PROTOCOL.md) and [held-out protocol](research/protocols/HELDOUT_PROTOCOL_2026_11_12.md) | [Seven-clip evaluation](research/results/DATASET_RESULTS_2026_10_02.md), [held-out results](research/results/HELDOUT_RESULTS_2026_11_12.md), and [color handling](research/results/COLOR_HANDLING_RESULTS_2026_10_02.md) |
| Shang-Chi development clip | [Hybrid MVP method](architecture/HYBRID_MVP.md) | [Initial quality results](research/results/QUALITY_RESULTS.md) and [same-size codec comparison](research/results/MATCHED_SIZE_RESULTS.md) |
| Complete player sessions | [Measurement protocol](research/protocols/PLAYER_SESSION_PROTOCOL_2026_11_12.md) | [Session measurements](research/results/PLAYER_SESSION_RESULTS_2026_11_12.md) and [Thor movie demonstration](research/results/MOVIE_DEMO_RESULTS_2026_11_12.md) |

The [research strategy](research/RESEARCH_STRATEGY_2026.md) describes the hypotheses and controls. The [prior-art map](research/PRIOR_ART_UPDATE_2026_10_02.md) places the work against related approaches. Selected supporting files are under [evidence](research/evidence/) and [figures](figures/). Raw runs, derived input media, and per-frame logs stay in the local research workspace.

## Manuscript and project records

| Record | Contents |
| --- | --- |
| [IEEE-style LaTeX project](siren_zip_paper/README.md) | Manuscript, references, figures, and build instructions |
| [Research checkpoint](research/results/NOVEMBER_CHECKPOINT_2026_11_18.md) | Scope and results recorded on 18 November |
| [November sprint](project/NOVEMBER_SPRINT_2026_11_12.md) and [end-semester plan](project/END_SEM_COMPLETION_PLAN.md) | Dated project plans, work completed, and follow-up items |
| [Submission requirements](project/SUBMISSION_REQUIREMENTS_2026_11_12.md) and [resource measurements](project/EDI_RESOURCE_MEASUREMENT_RUNBOOK.md) | Institutional deliverables and evidence collection |
| [Device test packet guide](project/DEVICE_TEST_PACKET_2026_11_12.md) | Rehearsal setup and cross-device measurements |
| [Early research draft](IEEE_RESEARCH_PAPER.md) and [technical disclosure](PATENT_DISCLOSURE.md) | Historical hypotheses and draft claims, retained for project history |
