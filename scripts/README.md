# Scripts Directory Guide

All scripts live directly in `scripts/` so existing test imports (`from scripts.<name> import ...`) and documentation commands remain stable. For common interactive tasks, prefer the unified [`siren-zip`](../src/cli.py) CLI entrypoint.

## 1. Applications, Launchers & Live Streaming

| Script | Purpose |
| :--- | :--- |
| `launch_vlc.py` | Primary SIREN-VLC desktop launcher (`siren-zip play`) |
| `launch_player.py` | Legacy continuous neural player launcher |
| `play_hybrid_mvp.py` | Standalone hybrid MVP comparison player |
| `play_long_stream.py` | Multi-chunk `NEU2` stream playback script |
| `serve_web_player.py` | Local HTTP server for the WebGPU player (`siren-zip web`) |
| `start_neural_broadcast.py` | Start Siren-Cast live WebSocket neural broadcaster |
| `watch_neural_stream.py` | Connect a standalone viewer to Siren-Cast |
| `run_fast_4k_player.py` | Fast 4K neural rendering harness |
| `smoke_reference_player.py` | Smoke test for the reference player |

## 2. Archiving, Export & Compression

| Script | Purpose |
| :--- | :--- |
| `export_neura.py` | Pack trained SIREN models into `.neura` (`siren-zip export`) |
| `export_reference_mp4.py` | Export reference MP4 control clips |
| `encode_archive.py`, `encode_hybrid_mvp.py` | Encode `.neura` archival and hybrid MVP profiles |
| `repack_neura.py` | Repackage existing `.neura` containers |
| `compress_cinema.py`, `compress_cinema_compact.py` | Multi-chunk cinema compression runs |
| `compress_convsiren.py`, `compress_perceptual.py` | ConvSIREN and perceptual-loss training/compression |
| `compress_long_video.py`, `compress_quality_budget.py`, `compress_universal.py` | Budgeted and long-form compression experiments |
| `train_image.py`, `train_video.py`, `render_video.py` | Standalone INR training and frame rendering |

## 3. Auditing, Verification & Session Telemetry

| Script | Purpose |
| :--- | :--- |
| `audit_archive.py` | Independent native SDR `.neura` audit (`siren-zip audit`) |
| `audit_bt709_references.py`, `audit_dcvc_baseline.py` | Color-contract and DCVC baseline audits |
| `verify_hybrid_mvp.py`, `verify_archive_seeks.py`, `verify_seek_accuracy.py` | Integrity, hash, and seek-accuracy checks |
| `evaluate_neura_quality.py`, `evaluate_unused_sources.py` | Quality evaluation across `.neura` outputs |
| `measure_archive_perceptual.py`, `measure_dataset_perceptual.py` | PSNR / SSIM / VMAF perceptual measurements |
| `measure_native_decode.py`, `measure_portable_decode.py` | Decode timing and portability measurements |
| `measure_player_session.py` | Headless Qt playback session receipt generator |
| `measure_quantization_gap.py`, `measure_resolution_ceiling.py` | Quantization loss and resolution ceiling checks |
| `preflight_check.py`, `preflight_dcvc.py`, `collect_device_info.py` | Environment and hardware diagnostics |
| `test_av_sync.py`, `test_sharpness.py`, `decode_hybrid_mvp.py`, `decode_dcvc_offline_check.py` | Targeted decode and sync checks |

## 4. Benchmarks, Baselines & Research Experiments

| Script | Purpose |
| :--- | :--- |
| `benchmark_matched_size.py`, `benchmark_rate_sweep.py` | Matched-budget AV1/hybrid and rate-distortion sweeps |
| `benchmark_project_dataset.py`, `benchmark_public_dataset.py` | Dataset-wide compression and metric runs |
| `benchmark_player_sessions.py`, `benchmark_viewer_decoder.py`, `benchmark_neura_playback.py` | Player and decoder throughput benchmarks |
| `benchmark_fused_kernel.py`, `benchmark_prefetch.py`, `benchmark_throughput.py`, `benchmark_lossless_archivers.py` | Kernel, prefetcher, and lossless archiver micro-benchmarks |
| `benchmark_native_corrections.py`, `compare_baseline.py`, `fit_av1_cq_control.py` | Control fitting and correction benchmarks |
| `run_dcvc_baseline.py`, `prepare_dcvc_inputs.py`, `fetch_public_benchmarks.py` | DCVC baseline execution and dataset preparation |
| `experiment_fitted_filter.py`, `experiment_segment_allocation.py`, `experiment_sparse_residual.py` | Experimental residual and segment-allocation studies |
| `quality_first_search.py`, `reproduce_eri_matched_av1.py`, `retarget_hybrid_gate.py` | Search, replication, and gate-retargeting scripts |
| `import_rate_points.py`, `inventory_project_dataset.py`, `plot_archival_experiments.py` | Result aggregation and plotting |
| `summarize_native_corrections.py`, `summarize_neural_baseline.py`, `summarize_project_dataset.py`, `summarize_rate_sweep.py` | Markdown/JSON summary generators |
| `run_4k_stress_test.py`, `continuous_zoom.py`, `slow_motion_demo.py`, `generate_test_target.py`, `simulate_remote_friend.py` | Visual stress tests and demos |

## 5. Packaging & Distribution

| Script | Purpose |
| :--- | :--- |
| `build_exe.py` | Build standalone PyInstaller executable (`siren-zip build`) |
| `build_portable_dist.py` | Create portable Windows distribution folder |
| `package_for_sharing.py`, `package_control_reference.py` | Bundle `.neura` archives and reference controls for sharing |
