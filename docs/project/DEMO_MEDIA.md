# Demo media and local outputs

The executable scripts resolve these paths from the repository root or `local_media/`. Keep local media in `local_media/` (gitignored) so the desktop library can find it without cluttering the repository root. The **Library** menu shows which pairs are available.

| Comparison | Original | Archive |
| --- | --- | --- |
| Movie Trailer 4K, default | movie_trailer_4k.mkv | movie_trailer_4k.neura |
| Spider-Man: Across the Spider-Verse | Spider-Man_Trailer.mp4 | demo_production/Spider-Man_Trailer.neura |
| Avengers: Doomsday | Doomsday_Trailer.mkv | Doomsday_Trailer.neura |
| Shang-Chi, AV1 reference | 13 secs test video.mkv | shangchi_13s_av1_1080_reference.neura |
| Shang-Chi, neural hybrid | 13 secs test video.mkv | shangchi_13s_hybrid_mvp.neura |
| Thor, Wakanda entry | Thor Arrives In Wakanda.mp4 in your home Downloads folder | runs/archival_encoder_2026_11_12/Thor_archival_libaom_timeline_v5.neura |
| Fast action | project dataset videos/02_fast_action.mp4 | runs/rate_sweep_2026_10_09/02_fast_action/15pct/av1/02_fast_action_av1_bt709.neura |
| Vidyo4 | datasets/quality_holdout_2026_11_18/vidyo4_720p_60fps.reference.mp4 | runs/eri_matched_2026_11_30/vidyo4/attempt_2/candidate.neura |
| Johnny | datasets/heldout_2026_11_12/Johnny_bt709_interpretation.ffv1.mkv | runs/heldout_2026_11_12/Johnny/20pct/Johnny_av1.neura |

Use **Open → Open File** to start a fresh export from media you can use for the demo. To add custom pairs to the **Library** menu without editing source files, set `SIREN_COMPARISON_MANIFEST` to a JSON file containing `[{"title": "...", "original": "...", "archive": "..."}]` (relative paths resolve from the manifest's folder). See the [public benchmark protocol](../research/protocols/PUBLIC_BENCHMARK_PROTOCOL.md) and [dataset guide](../../datasets/README.md) for research inputs.

The legacy repository samples, e.g. Movie_Trailer_1080p.mp4 and cinema_full.neura, support existing script and web workflows. Before using any pair for measurement, verify the same time range and decoded frame alignment. The existing bundled trailer files differ in duration.

## Where to put new files

| File | Location |
| --- | --- |
| Encoder output, intermediate media, profiling traces, or per-frame scores | runs/ |
| Build staging, local scratch material, or archived diagnostics | .runtime/ |
| Download records, input hashes, and small benchmark manifests | datasets/ |
| Selected figures and summary evidence intended for review | docs/figures/ or docs/research/evidence/ |
| Submission PDFs, device packets, or rendered presentation exports | Keep the delivery files locally. The manuscript source and rehearsal guides are tracked separately. |

Older encodes and their resumable chunks that are outside current workflows are in runs/local-legacy-archives/. The local index lists the original filenames in case an older experiment needs to be restored.

[Back to the documentation index](../README.md)
